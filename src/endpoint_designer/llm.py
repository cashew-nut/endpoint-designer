"""One provider-neutral model client, for the build's two model roles and the
endpoint selection agent's two (advise, judge).

Every request is a single forced tool
call (the tool's JSON schema *is* the output schema), and the wire format is
chosen from the base URL. Plain `requests`, so it shares the OS trust store
set up in http.py and adds no SDK.

  provider  | wire      | auth                  | typical base URL
  ----------|-----------|-----------------------|-----------------------------------------
  anthropic | Anthropic | x-api-key             | (unset) api.anthropic.com
  openai    | OpenAI    | Authorization: Bearer | a gateway, LiteLLM, OpenRouter, Ollama,
            |           |                       | LM Studio, macOS 27's `fm serve`, afm
  azure     | OpenAI    | api-key               | <resource>.openai.azure.com, or any URL
            |           |                       | with DESIGNER_LLM_API_VERSION set

Settings (environment, or a `.env` file in the working directory):

  DESIGNER_LLM_API_KEY, DESIGNER_LLM_BASE_URL, DESIGNER_LLM_PROVIDER (auto),
  DESIGNER_LLM_API_VERSION, DESIGNER_LLM_MODEL (default claude-sonnet-5-5),
  DESIGNER_LLM_CONCURRENCY (calls at once: default 4, 1 for a local server)
  DESIGNER_LLM_THINKING (for a model that thinks before it answers):
      off   ask the server to answer without thinking
      4000  give every call that many more output tokens to think in
  DESIGNER_LLM_PRICE_INPUT, DESIGNER_LLM_PRICE_OUTPUT (USD per million tokens;
      known for Claude models), DESIGNER_LLM_BUDGET_USD (a hard cap per run): spend.py
  DESIGNER_LLM_SERVE, DESIGNER_LLM_SERVE_TIMEOUT (starting a local server: serve.py)

and per role, each overriding the shared value:

  DESIGNER_LLM_MODEL_TRIAGE, DESIGNER_LLM_TRIAGE_BASE_URL, DESIGNER_LLM_TRIAGE_API_KEY, ...
  DESIGNER_LLM_MODEL_EXTRACT, DESIGNER_LLM_EXTRACT_BASE_URL, ...
  DESIGNER_LLM_MODEL_ADVISE, ...  (`designer advise`: the endpoint selection tool loop, agent.py)
  DESIGNER_LLM_MODEL_JUDGE, ...   (`designer eval advise --judge`: scores the answers against a rubric)

The model name `rules` means no model: callers run their deterministic
baseline instead, so a build works with nothing configured.

Some local servers (an Apple on-device wrapper, small Ollama models) don't do
tool calls. When a reply has no tool call, its text is read as the JSON
object instead, which the prompt also asks for, so those still work.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import requests

from . import http as _http  # noqa: F401  (OS trust store for requests)

if TYPE_CHECKING:
    from . import spend

DEFAULT_MODEL = "claude-sonnet-5-5"
RULES = "rules"
ROLES = ("triage", "extract", "advise", "judge")
ANTHROPIC_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
# Answers worth waiting for and asking again: rate limits, overload (529), a
# gateway's hiccup.
RETRY_STATUS = (408, 429, 500, 502, 503, 504, 529)
RETRIES = 4
# Seconds to wait for a model on this machine: a long answer (an abstract with
# many arms) can take minutes on a laptop, and a hosted API's limit cuts it off.
LOCAL_TIMEOUT = 900


class LLMError(RuntimeError):
    pass


def settings_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """The settings: `env` when given, else .env with the environment over it."""
    return {**_dotenv(), **os.environ} if env is None else env


def _dotenv(path: Path = Path(".env")) -> dict[str, str]:
    """KEY=value lines of a .env file; the environment wins over it."""
    out: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            m = re.match(r"^\s*(?:export\s+)?([A-Z0-9_]+)\s*=\s*(.*?)\s*$", line)
            if m and not line.lstrip().startswith("#"):
                value = m.group(2)
                if value[:1] in ("'", '"'):  # quoted: kept as written, spaces too ("search_query: ")
                    value = value[1:].split(value[0], 1)[0]
                else:  # "auto   # anthropic | openai": an unquoted value ends at a " #" comment
                    value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
                out[m.group(1)] = value
    return out


@dataclass(frozen=True)
class ModelConfig:
    role: str
    model: str
    provider: str  # anthropic | openai | azure | rules
    base_url: str
    api_key: str
    api_version: str = ""
    concurrency: int = 1  # calls in flight at once (DESIGNER_LLM_CONCURRENCY)
    thinking: str = ""  # DESIGNER_LLM_THINKING: "" (as the server likes), "off", or extra tokens per call

    @property
    def is_rules(self) -> bool:
        return self.model == RULES

    @property
    def is_local(self) -> bool:
        return (urlparse(self.base_url if "//" in self.base_url else f"//{self.base_url}").hostname or "") \
            in LOCAL_HOSTS

    @property
    def thinking_off(self) -> bool:
        return self.thinking.lower() in ("off", "no", "none", "false")

    @property
    def thinking_tokens(self) -> int:
        """Output tokens added to every call's limit, for the model to think in."""
        return int(self.thinking) if self.thinking.isdigit() else 0

    def describe(self) -> str:
        if self.is_rules:
            return "rules (no model)"
        where = urlparse(self.base_url).netloc or "api.anthropic.com"
        think = (", thinking off" if self.thinking_off
                 else f", +{self.thinking_tokens:,} tokens to think" if self.thinking_tokens else "")
        return f"{self.model} via {self.provider} at {where}{think}"


def resolve_provider(base_url: str, override: str = "", api_version: str = "") -> str:
    """Which wire a URL speaks, unless DESIGNER_LLM_PROVIDER says otherwise.
    No URL means Anthropic's own API; an unknown host means the OpenAI wire,
    which nearly every gateway and local server speaks."""
    override = (override or "").strip().lower()
    if override and override != "auto":
        if override not in ("anthropic", "openai", "azure"):
            raise LLMError(f"unknown DESIGNER_LLM_PROVIDER {override!r}: use anthropic, openai, azure or auto")
        return override
    if not base_url.strip():
        return "anthropic"
    host = (urlparse(base_url if "//" in base_url else f"https://{base_url}").hostname or "").lower()
    if host.endswith("anthropic.com"):
        return "anthropic"
    if api_version.strip() or "azure.com" in host or "azure-api.net" in host:
        return "azure"
    return "openai"


def config_for(role: str, model: str | None = None, env: dict[str, str] | None = None) -> ModelConfig:
    """The settings for one role. `model` (e.g. from --model) wins over the
    environment."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    e = settings_env(env)
    r = role.upper()

    def get(name: str, default: str = "") -> str:
        return (e.get(f"DESIGNER_LLM_{r}_{name}") or e.get(f"DESIGNER_LLM_{name}") or default).strip()

    model = model or e.get(f"DESIGNER_LLM_MODEL_{r}") or e.get("DESIGNER_LLM_MODEL") or DEFAULT_MODEL
    if model == RULES:
        return ModelConfig(role, RULES, RULES, "", "")
    base_url = get("BASE_URL")
    api_version = get("API_VERSION")
    provider = resolve_provider(base_url, get("PROVIDER"), api_version)
    api_key = get("API_KEY") or (e.get("ANTHROPIC_API_KEY", "") if provider == "anthropic" else "")
    # A local server (Ollama, `fm serve`) runs one model on this machine:
    # parallel calls would only queue there. A hosted API answers several at once.
    local = (urlparse(base_url if "//" in base_url else f"//{base_url}").hostname or "") in LOCAL_HOSTS
    try:
        concurrency = max(1, int(get("CONCURRENCY") or (1 if local else 4)))
    except ValueError as exc:
        raise LLMError(f"DESIGNER_LLM_CONCURRENCY must be a whole number, not {get('CONCURRENCY')!r}") from exc
    thinking = get("THINKING")
    if thinking and thinking.lower() not in ("auto", "off", "no", "none", "false") and not thinking.isdigit():
        raise LLMError(f"DESIGNER_LLM_THINKING must be off, auto or a number of tokens, not {thinking!r}")
    thinking = "" if thinking.lower() == "auto" else thinking
    return ModelConfig(role, model, provider, base_url, api_key, api_version, concurrency, thinking)


def request_chars(cfg: ModelConfig, system: str, prompt: str, tool: dict) -> int:
    """About how long a request's text is, for estimating its input tokens.
    The OpenAI wire also puts the schema in the prompt (_JSON_FALLBACK)."""
    schema = len(json.dumps(tool))
    return len(system) + len(prompt) + schema + (0 if cfg.provider == "anthropic" else schema + len(_JSON_FALLBACK))


def call_tool(cfg: ModelConfig, *, system: str, prompt: str, tool: dict, max_tokens: int = 1500,
              timeout: float = 120, session: requests.Session | None = None,
              usage: spend.Usage | None = None) -> dict:
    """One forced call of `tool` ({name, description, input_schema}); returns
    its arguments. Raises LLMError with the provider's own message on failure.
    `max_tokens` is the answer's limit: DESIGNER_LLM_THINKING=<n> adds n for
    thinking. Inside `spend.metering` the call is held to the budget and
    logged with its tokens (spend.BudgetExceeded when it doesn't fit);
    `usage`, when given, is filled in either way."""
    from . import spend

    if cfg.is_rules:
        raise LLMError("the rules model makes no calls")
    limit = max_tokens + cfg.thinking_tokens
    if cfg.is_local:
        timeout = max(timeout, LOCAL_TIMEOUT)
    usage = usage if usage is not None else spend.Usage()
    usage.limit = limit
    meter = spend.active()
    held = meter.reserve(cfg, request_chars(cfg, system, prompt, tool), limit) if meter else 0.0
    try:
        ans = _call(cfg, system, prompt, tool, limit, timeout, session, usage)
    except LLMError as exc:
        err = exc
        if usage.ran_out:
            err = LLMError(f"ran out of tokens before answering: used {usage.output:,} of {limit:,} output tokens"
                           + (f", {usage.thinking:,} of them thinking" if usage.thinking else "")
                           + ". " + spend.thinking_hint(usage))
        if meter:
            meter.settle(cfg, held, usage, ok=False, error=str(err))
        if err is exc:
            raise
        raise err from None
    if meter:
        meter.settle(cfg, held, usage, ok=True)
    return ans


def _call(cfg: ModelConfig, system: str, prompt: str, tool: dict, max_tokens: int, timeout: float,
          session: requests.Session | None, usage) -> dict:
    from . import serve, spend

    serve.ensure(cfg)  # inside `serve.serving`: start a local server that isn't running yet
    s = session or _session()
    if cfg.provider == "anthropic":
        if not cfg.api_key:
            raise LLMError("no API key: set DESIGNER_LLM_API_KEY (or ANTHROPIC_API_KEY), or use --model rules")
        url = (cfg.base_url or ANTHROPIC_URL).rstrip("/")
        url = url if url.endswith("/v1") else url + "/v1"
        body = {"model": cfg.model, "max_tokens": max_tokens, "system": system, "tools": [tool],
                "tool_choice": {"type": "tool", "name": tool["name"]},
                "messages": [{"role": "user", "content": prompt}]}
        if cfg.thinking_off:
            body["output_config"] = {"effort": "low"}  # the least thinking the newest models allow
        headers = {"x-api-key": cfg.api_key, "anthropic-version": ANTHROPIC_VERSION}
        try:
            resp = _post(s, url + "/messages", body, timeout, headers, usage=usage)
        except LLMError as exc:
            if not (str(exc).startswith("400 ") and "tool_choice" in str(exc)):
                raise
            # The newest Claude models refuse a forced tool: ask for it instead.
            body["tool_choice"] = {"type": "auto"}
            body["messages"][0]["content"] = prompt + f"\n\nAnswer by calling the {tool['name']} tool."
            resp = _post(s, url + "/messages", body, timeout, headers, usage=usage)
        spend.read_usage(resp, "anthropic", usage)
        for block in resp.get("content", []):
            if block.get("type") == "tool_use":
                return block.get("input") or {}
        text = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
        return _json_from_text(text, resp.get("stop_reason"))

    # OpenAI wire (openai, azure, and every local server)
    fn = {"type": "function", "function": {"name": tool["name"], "description": tool.get("description", ""),
                                           "parameters": _ordered(tool["input_schema"])}}
    body = {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt + _JSON_FALLBACK.format(
                             schema=json.dumps(tool["input_schema"]))}],
            "tools": [fn], "tool_choice": {"type": "function", "function": {"name": tool["name"]}},
            # Said outright: macOS 27's `fm serve` streams unless told not to.
            "max_tokens": max_tokens, "stream": False}
    if cfg.thinking_off:
        body.update(_NO_THINKING)
        if cfg.is_local:
            body.update(_NO_THINKING_LOCAL)
    headers = {}
    base = cfg.base_url.rstrip("/")
    if cfg.provider == "azure":
        headers["api-key"] = cfg.api_key
        if "/deployments/" not in base and not base.endswith("/openai/v1"):
            base = f"{base}/openai/deployments/{cfg.model}"
        url = f"{base}/chat/completions" + (f"?api-version={cfg.api_version}" if cfg.api_version else "")
    else:
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        url = f"{base}/chat/completions"
    body["model"] = cfg.model
    for _ in range(3):  # each retry drops one thing the server refused
        try:
            resp = _post(s, url, body, timeout, headers, usage=usage)
            break
        except LLMError as exc:
            err = str(exc)
            if "max_tokens" in err and "max_completion_tokens" in err and "max_tokens" in body:
                # OpenAI's reasoning models take max_completion_tokens instead.
                body["max_completion_tokens"] = body.pop("max_tokens")
            elif re.match(r"(400|422) ", err) and any(k in body and k in err for k in _THINKING_KEYS):
                # A server that doesn't know the switches for thinking: ask without them.
                for k in _THINKING_KEYS:
                    body.pop(k, None)
            elif re.match(r"(400|422) ", err) and re.search(r"tool|function", err, re.IGNORECASE) and "tools" in body:
                # A local server that refuses tools: the prompt already asks for
                # the bare JSON object, which is read from the reply's text.
                body.pop("tools")
                body.pop("tool_choice")
            else:
                raise
    else:
        resp = _post(s, url, body, timeout, headers, usage=usage)
    spend.read_usage(resp, "openai", usage)
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    for call in msg.get("tool_calls") or []:
        args = (call.get("function") or {}).get("arguments") or "{}"
        try:
            return json.loads(args) if isinstance(args, str) else args
        except ValueError as exc:
            if usage.ran_out:
                raise LLMError("the model ran out of tokens before answering") from exc
            raise LLMError(f"tool arguments are not JSON: {args[:200]}") from exc
    return _json_from_text(msg.get("content") or "", choice.get("finish_reason"))


def _ordered(schema):
    """The schema with an "x-order" on every object, listing its properties as
    written: macOS 27's `fm serve` generates fields in that order (otherwise
    alphabetically), and other servers ignore the key."""
    if isinstance(schema, list):
        return [_ordered(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: _ordered(v) for k, v in schema.items()}
    if isinstance(schema.get("properties"), dict) and "x-order" not in schema:
        out["x-order"] = list(schema["properties"])
    return out


# Asking an OpenAI-wire server not to think: vLLM and SGLang pass
# chat_template_kwargs to the chat template (Qwen3, GLM and their
# derivatives read enable_thinking); hosted GLM APIs take `thinking`. Ollama
# ignores both and reads reasoning_effort, which is only sent to a server on this
# machine (hosted reasoning models refuse "none"). A server that refuses any of
# them is asked again without.
_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}, "thinking": {"type": "disabled"}}
_NO_THINKING_LOCAL = {"reasoning_effort": "none"}
_THINKING_KEYS = (*_NO_THINKING, *_NO_THINKING_LOCAL)

_JSON_FALLBACK = ("\n\nIf you cannot call the tool, reply with only a JSON object matching this schema, "
                  "and nothing else:\n{schema}")


_local = threading.local()


def _session() -> requests.Session:
    """One session per thread, so connections are reused between calls."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def _post(s: requests.Session, url: str, body: dict, timeout: float, headers: dict, *,
          retries: int = RETRIES, log=None, usage=None) -> dict:
    """POST, waiting and trying again (up to `retries` times) on a rate limit,
    an overload or a dropped connection: as long as the server says
    (Retry-After), else 2, 4, 8 s and so on, with jitter so parallel calls
    don't come back together. `log`, when given, hears of each retry."""
    for attempt in range(retries + 1):
        wait = None
        try:
            r = s.post(url, json=body, headers={"content-type": "application/json", **headers}, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            err = LLMError(f"could not reach {url}: {exc}")
            if usage is not None and isinstance(exc, requests.Timeout):
                usage.timeouts += 1  # the server may have run (and billed) it
        except requests.RequestException as exc:
            raise LLMError(f"could not reach {url}: {exc}") from exc
        else:
            if r.status_code < 400:
                try:
                    return r.json()
                except ValueError as exc:
                    raise LLMError(f"not JSON from {url}: {r.text[:200]}") from exc
            err = LLMError(f"{r.status_code} from {url}: {r.text[:300]}")
            if r.status_code not in RETRY_STATUS:
                raise err
            after = r.headers.get("retry-after", "")
            wait = float(after) if re.fullmatch(r"\d+(\.\d+)?", after.strip()) else None
        if attempt == retries:
            raise err
        if log:
            log(f"{str(err)[:160]}; trying again")
        time.sleep(min(wait if wait is not None else 2 ** (attempt + 1), 60) * random.uniform(1.0, 1.25))
    raise AssertionError("unreachable")


def _json_from_text(text: str, stop_reason) -> dict:
    """The first JSON object in a reply that made no tool call."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    if stop_reason in ("max_tokens", "length"):
        raise LLMError("the model ran out of tokens before answering")
    raise LLMError(f"the model made no tool call and gave no JSON (stop reason {stop_reason})")


class CachedModel:
    """One role's model, with its answers kept in the cache (cache/llm/,
    keyed by a hash of the request), so a rebuild makes no calls and an
    offline build only reads them. Safe to share between threads; `map`
    runs calls `cfg.concurrency` at a time."""

    def __init__(self, cfg: ModelConfig, cache, *, offline: bool = False, log=lambda _m: None,
                 estimate: spend.Estimate | None = None):
        self.cfg, self.cache, self.offline, self.log = cfg, cache, offline, log
        self.estimate = estimate  # count the calls a run would make, and make none
        self.skipped_offline = 0  # asks with no cached answer, offline
        self.skipped_budget = 0  # asks not sent: the budget ran out, or the role was stopped
        self._unsent: set[str] = set()
        self._lock = threading.Lock()

    def ask(self, *, system: str, prompt: str, tool: dict, max_tokens: int = 1500) -> dict | None:
        """The answer, or None: offline with no cached answer, over budget, or
        a failed call (logged)."""
        from . import spend

        cfg = self.cfg
        key = hashlib.sha256(json.dumps([cfg.provider, cfg.model, system, prompt, tool], sort_keys=True)
                             .encode()).hexdigest()[:32]
        if self.cache.has("llm", key, "json"):
            if self.estimate is not None:
                self.estimate.hit(key)
            return json.loads(self.cache.path("llm", key, "json").read_text())
        if self.estimate is not None:
            self.estimate.add(cfg, key, request_chars(cfg, system, prompt, tool), max_tokens + cfg.thinking_tokens)
            return None
        if self.offline:
            with self._lock:
                self.skipped_offline += 1
            return None
        try:
            ans = call_tool(cfg, system=system, prompt=prompt, tool=tool, max_tokens=max_tokens)
        except spend.BudgetExceeded:
            with self._lock:
                if key not in self._unsent:  # the same ask comes twice (a prefetch, then the read)
                    self._unsent.add(key)
                    self.skipped_budget += 1
            return None
        except LLMError as exc:
            meter = spend.active()
            if meter is None or not meter.every_call:  # the meter has already logged it
                self.log(f"model call failed, skipped: {exc}")
            return None
        self.cache.put("llm", key, "json", json.dumps(ans).encode(), f"model:{cfg.provider}/{cfg.model}")
        return ans

    def map(self, fn, items: list) -> list:
        """`[fn(x) for x in items]`, `cfg.concurrency` at a time (calls wait
        on the network), in order."""
        if self.cfg.concurrency <= 1 or len(items) <= 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            return list(pool.map(fn, items))
