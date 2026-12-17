"""One provider-neutral model client, for the build's two model roles.

Modelled on lazy-bi's app/llmclient.py: every request is a single forced tool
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
  DESIGNER_LLM_API_VERSION, DESIGNER_LLM_MODEL (default claude-sonnet-5-5)

and per role, each overriding the shared value:

  DESIGNER_LLM_MODEL_TRIAGE, DESIGNER_LLM_TRIAGE_BASE_URL, DESIGNER_LLM_TRIAGE_API_KEY, ...
  DESIGNER_LLM_MODEL_EXTRACT, DESIGNER_LLM_EXTRACT_BASE_URL, ...

The model name `rules` means no model: callers run their deterministic
baseline instead, so a build works with nothing configured.

Some local servers (an Apple on-device wrapper, small Ollama models) don't do
tool calls. When a reply has no tool call, its text is read as the JSON
object instead, which the prompt also asks for, so those still work.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests

from . import http as _http  # noqa: F401  (OS trust store for requests)

DEFAULT_MODEL = "claude-sonnet-5-5"
RULES = "rules"
ROLES = ("triage", "extract")
ANTHROPIC_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"


class LLMError(RuntimeError):
    pass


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

    @property
    def is_rules(self) -> bool:
        return self.model == RULES

    def describe(self) -> str:
        if self.is_rules:
            return "rules (no model)"
        where = urlparse(self.base_url).netloc or "api.anthropic.com"
        return f"{self.model} via {self.provider} at {where}"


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
    e = {**_dotenv(), **os.environ} if env is None else env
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
    return ModelConfig(role, model, provider, base_url, api_key, api_version)


def call_tool(cfg: ModelConfig, *, system: str, prompt: str, tool: dict, max_tokens: int = 1500,
              timeout: float = 120, session: requests.Session | None = None) -> dict:
    """One forced call of `tool` ({name, description, input_schema}); returns
    its arguments. Raises LLMError with the provider's own message on failure."""
    if cfg.is_rules:
        raise LLMError("the rules model makes no calls")
    s = session or requests.Session()
    if cfg.provider == "anthropic":
        if not cfg.api_key:
            raise LLMError("no API key: set DESIGNER_LLM_API_KEY (or ANTHROPIC_API_KEY), or use --model rules")
        url = (cfg.base_url or ANTHROPIC_URL).rstrip("/")
        url = url if url.endswith("/v1") else url + "/v1"
        body = {"model": cfg.model, "max_tokens": max_tokens, "system": system, "tools": [tool],
                "tool_choice": {"type": "tool", "name": tool["name"]},
                "messages": [{"role": "user", "content": prompt}]}
        resp = _post(s, url + "/messages", body, timeout,
                     {"x-api-key": cfg.api_key, "anthropic-version": ANTHROPIC_VERSION})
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
    try:
        resp = _post(s, url, body, timeout, headers)
    except LLMError as exc:
        if "max_tokens" in str(exc) and "max_completion_tokens" in str(exc):
            # OpenAI's reasoning models take max_completion_tokens instead.
            body["max_completion_tokens"] = body.pop("max_tokens")
        elif re.match(r"(400|422) ", str(exc)) and re.search(r"tool|function", str(exc), re.I):
            # A local server that refuses tools: the prompt already asks for
            # the bare JSON object, which is read from the reply's text.
            body.pop("tools")
            body.pop("tool_choice")
        else:
            raise
        resp = _post(s, url, body, timeout, headers)
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    for call in msg.get("tool_calls") or []:
        args = (call.get("function") or {}).get("arguments") or "{}"
        try:
            return json.loads(args) if isinstance(args, str) else args
        except ValueError as exc:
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


_JSON_FALLBACK = ("\n\nIf you cannot call the tool, reply with only a JSON object matching this schema, "
                  "and nothing else:\n{schema}")


def _post(s: requests.Session, url: str, body: dict, timeout: float, headers: dict) -> dict:
    try:
        r = s.post(url, json=body, headers={"content-type": "application/json", **headers}, timeout=timeout)
    except requests.RequestException as exc:
        raise LLMError(f"could not reach {url}: {exc}") from exc
    if r.status_code >= 400:
        raise LLMError(f"{r.status_code} from {url}: {r.text[:300]}")
    try:
        return r.json()
    except ValueError as exc:
        raise LLMError(f"not JSON from {url}: {r.text[:200]}") from exc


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
        raise LLMError("the model ran out of tokens before answering; raise max_tokens")
    raise LLMError(f"the model made no tool call and gave no JSON (stop reason {stop_reason})")
