"""`designer advise`: the endpoint selection workflow as a tool loop, headless.

People run the workflow in Claude Desktop or Claude Code over `designer mcp`.
This runs the same prompt (workflow.py) against the same MCP server, in
process, with the configured model (DESIGNER_LLM_*, or DESIGNER_LLM_*_ADVISE
for this role), so the scenario set can be scored after every change
(`designer eval advise`). It records every tool call and every tool answer,
which is what the evaluation checks the answer's numbers against.

Both wires of llm.py: the Anthropic Messages API (tool_use / tool_result
blocks) and the OpenAI chat completions wire (tool_calls / tool messages),
which gateways and local servers speak.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import graph_app, llm, workflow

MAX_TURNS = 30
MAX_TOOL_CALLS = 40  # tool calls per brief; past it the model is asked to write its answer
MAX_TOKENS = 8_000  # longest single reply: short enough to arrive before a gateway's own time limit
CONTINUATIONS = 3  # an answer cut off at MAX_TOKENS is continued this many times
REQUEST_TIMEOUT = 600  # seconds for one model reply
RETRIES = 1  # a model call that times out or is refused as overloaded is tried once more, not four times
TIME_LIMIT = 900  # seconds per brief; past it the model is asked to write its answer
RESULT_CHARS = 25_000  # a tool answer longer than this is cut, and the model is told so
# Tool answers kept in full in the conversation (about 40k tokens, re-sent every turn). Past this the oldest are
# replaced by a stub, so a long run does not outgrow the model's context window.
CONTEXT_CHARS = 160_000
ELIDED = "[earlier tool result removed to keep the conversation within the context window; call the tool again if needed]"


@dataclass
class ToolCall:
    tool: str
    args: dict
    error: bool
    chars: int


@dataclass
class Advice:
    brief: str
    model: str
    answer: str
    calls: list[ToolCall] = field(default_factory=list)
    tool_text: list[str] = field(default_factory=list)  # every tool answer, as the model saw it
    seconds: float = 0.0
    stopped: str = "answered"  # answered | max_turns | truncated | error
    error: str | None = None
    input_tokens: int = 0  # as the provider reported them, summed over the run
    output_tokens: int = 0


def run(db: Path | str, brief: str, cfg: llm.ModelConfig, *, max_turns: int = MAX_TURNS,
        max_tokens: int = MAX_TOKENS, time_limit: float = TIME_LIMIT, max_tool_calls: int = MAX_TOOL_CALLS,
        log=lambda _m: None) -> Advice:
    """Answer one brief with the workflow: the model calls the MCP tools until it writes its answer, or until
    `max_turns`, `time_limit` (seconds) or `max_tool_calls`, when it is asked to write it from what it has."""
    return asyncio.run(_run(Path(db), brief, cfg, max_turns, max_tokens, time_limit, max_tool_calls, log))


async def _run(db: Path, brief: str, cfg: llm.ModelConfig, max_turns: int, max_tokens: int, time_limit: float,
               max_tool_calls: int, log) -> Advice:
    from mcp import Client

    from .mcp_server import create_server

    if cfg.is_rules:
        raise llm.LLMError("advise needs a model: set DESIGNER_LLM_MODEL (or --model); 'rules' makes no calls")
    from . import serve

    serve.ensure(cfg)  # inside `serve.serving`: start a local server that isn't running yet
    started = time.monotonic()
    out = Advice(brief, cfg.describe(), "")
    async with Client(create_server(db)) as client:
        tools = [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                 for t in (await client.list_tools()).tools if t.name not in graph_app.TOOLS]
        wire = _Anthropic(cfg, tools) if cfg.provider == "anthropic" else _OpenAI(cfg, tools)
        wire.log = log
        wire.start(workflow.WORKFLOW, brief)
        for turn in range(max_turns + 1):
            # Out of turns or time: ask for the answer, with no tools.
            final = (turn == max_turns or time.monotonic() - started > time_limit
                     or len(out.calls) >= max_tool_calls)
            log(f"turn {turn + 1}: waiting for the model" + (" to write its answer" if final else "") + "…")
            t0 = time.monotonic()
            try:
                text, calls = wire.ask(max_tokens, tools_allowed=not final)
                for _ in range(CONTINUATIONS):  # cut off mid-answer: ask it to carry on
                    if calls or not wire.truncated:
                        break
                    log("the answer reached --max-tokens; asking the model to continue")
                    more, calls = wire.ask(max_tokens, tools_allowed=False, prompt="Continue exactly where you "
                                           "stopped, without repeating anything.")
                    text += more
            except llm.LLMError as exc:
                out.stopped, out.error = "error", str(exc)
                break
            finally:
                out.input_tokens, out.output_tokens = wire.input_tokens, wire.output_tokens
            log(f"  {time.monotonic() - t0:.0f} s · {len(calls)} tool call(s) · {out.output_tokens:,} tokens out so far")
            if not calls:
                out.answer = text
                out.stopped = "truncated" if wire.truncated else "max_turns" if final else "answered"
                break
            results = []
            for call_id, name, args in calls:
                log(f"{name} {json.dumps(args, ensure_ascii=False)[:160]}")
                r = await client.call_tool(name, args)
                body = "\n".join(getattr(c, "text", "") for c in r.content)
                if len(body) > RESULT_CHARS:
                    body = body[:RESULT_CHARS] + f"\n[cut at {RESULT_CHARS} characters: narrow the query]"
                out.calls.append(ToolCall(name, args, bool(r.is_error), len(body)))
                out.tool_text.append(body)
                results.append((call_id, body, bool(r.is_error)))
            wire.results(results)
            wire.elide(CONTEXT_CHARS)
    out.seconds = round(time.monotonic() - started, 1)
    return out


class _Anthropic:
    def __init__(self, cfg: llm.ModelConfig, tools: list[dict]):
        if not cfg.api_key:
            raise llm.LLMError("no API key: set DESIGNER_LLM_API_KEY (or ANTHROPIC_API_KEY)")
        self.cfg, self.tools = cfg, tools
        url = (cfg.base_url or llm.ANTHROPIC_URL).rstrip("/")
        self.url = (url if url.endswith("/v1") else url + "/v1") + "/messages"
        self.headers = {"x-api-key": cfg.api_key, "anthropic-version": llm.ANTHROPIC_VERSION}
        self.messages: list[dict] = []
        self.session = llm._session()
        self.truncated = False
        self.input_tokens = self.output_tokens = 0
        self.log = None

    def start(self, system: str, brief: str) -> None:
        self.system = system
        self.messages = [{"role": "user", "content": brief}]

    def ask(self, max_tokens: int, tools_allowed: bool = True, prompt: str | None = None):
        if not tools_allowed and prompt is None:
            prompt = OUT_OF_TURNS
        if prompt:
            self.messages.append({"role": "user", "content": prompt})
        # Tools are always declared (a conversation holding tool_use blocks must declare them); when the model
        # is to write, tool_choice says it may not call one.
        body = {"model": self.cfg.model, "max_tokens": max_tokens, "system": self.system,
                "messages": self.messages, "tools": self.tools}
        if not tools_allowed:
            body["tool_choice"] = {"type": "none"}
        resp = llm._post(self.session, self.url, body, REQUEST_TIMEOUT, self.headers, retries=RETRIES, log=self.log)
        usage = resp.get("usage") or {}
        self.input_tokens += usage.get("input_tokens") or 0
        self.output_tokens += usage.get("output_tokens") or 0
        content = resp.get("content", [])
        calls = [(b["id"], b["name"], b.get("input") or {}) for b in content if b.get("type") == "tool_use"]
        text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        self.truncated = resp.get("stop_reason") == "max_tokens"
        if calls and self.truncated:  # a tool call cut off mid-arguments: drop it, keep the text
            content, calls = [b for b in content if b.get("type") == "text"], []
        self.messages.append({"role": "assistant", "content": content or [{"type": "text", "text": "…"}]})
        return text, calls

    def results(self, results) -> None:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": cid, "content": body, **({"is_error": True} if err else {})}
            for cid, body, err in results]})

    def elide(self, budget: int) -> None:
        blocks = [b for m in self.messages if m["role"] == "user" and isinstance(m["content"], list)
                  for b in m["content"] if b.get("type") == "tool_result"]
        _elide(blocks, budget)


class _OpenAI:
    def __init__(self, cfg: llm.ModelConfig, tools: list[dict]):
        self.cfg = cfg
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"][:1024],
                                                        "parameters": plain_schema(t["input_schema"])}}
                      for t in tools]
        base = cfg.base_url.rstrip("/")
        self.headers = {}
        if cfg.provider == "azure":
            self.headers["api-key"] = cfg.api_key
            if "/deployments/" not in base and not base.endswith("/openai/v1"):
                base = f"{base}/openai/deployments/{cfg.model}"
            self.url = f"{base}/chat/completions" + (f"?api-version={cfg.api_version}" if cfg.api_version else "")
        else:
            if cfg.api_key:
                self.headers["Authorization"] = f"Bearer {cfg.api_key}"
            self.url = f"{base}/chat/completions"
        self.session = llm._session()
        self.tokens_key = "max_tokens"
        self.truncated = False
        self.input_tokens = self.output_tokens = 0
        self.log = None

    def start(self, system: str, brief: str) -> None:
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": brief}]

    def ask(self, max_tokens: int, tools_allowed: bool = True, prompt: str | None = None):
        if not tools_allowed and prompt is None:
            prompt = OUT_OF_TURNS
        if prompt:
            self.messages.append({"role": "user", "content": prompt})
        body = {"model": self.cfg.model, "messages": self.messages, self.tokens_key: max_tokens, "stream": False,
                "tools": self.tools}
        if not tools_allowed:
            body["tool_choice"] = "none"
        try:
            resp = llm._post(self.session, self.url, body, REQUEST_TIMEOUT, self.headers, retries=RETRIES, log=self.log)
        except llm.LLMError as exc:
            if "max_tokens" in str(exc) and "max_completion_tokens" in str(exc):
                self.tokens_key = "max_completion_tokens"  # OpenAI's reasoning models
                body["max_completion_tokens"] = body.pop("max_tokens")
                resp = llm._post(self.session, self.url, body, REQUEST_TIMEOUT, self.headers, retries=RETRIES, log=self.log)
            else:
                raise
        usage = resp.get("usage") or {}
        self.input_tokens += usage.get("prompt_tokens") or 0
        self.output_tokens += usage.get("completion_tokens") or 0
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        self.truncated = choice.get("finish_reason") == "length"
        if self.truncated:  # a tool call cut off mid-arguments is dropped; the text is kept
            msg = {k: v for k, v in msg.items() if k != "tool_calls"}
        self.messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
                             | {"role": "assistant"})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                args = {}
            calls.append((c.get("id"), fn.get("name"), args))
        return msg.get("content") or "", calls

    def results(self, results) -> None:
        for cid, body, _err in results:
            self.messages.append({"role": "tool", "tool_call_id": cid, "content": body})

    def elide(self, budget: int) -> None:
        _elide([m for m in self.messages if m["role"] == "tool"], budget)


OUT_OF_TURNS = "Out of tool calls: write your answer now from what the tools returned."


def _elide(results: list[dict], budget: int) -> None:
    """Replace the oldest tool results' text with a stub until those kept fit `budget` characters.
    The newest result always stays."""
    total = sum(len(r["content"]) for r in results if isinstance(r.get("content"), str))
    for r in results[:-1]:
        if total <= budget:
            return
        if isinstance(r.get("content"), str) and r["content"] != ELIDED:
            total -= len(r["content"]) - len(ELIDED)
            r["content"] = ELIDED


def plain_schema(schema):
    """A tool's JSON schema in the plainest form, for OpenAI-wire servers and
    gateways, some of which refuse what MCP's generated schemas carry: titles,
    null defaults, and optional values written as anyOf [type, null] (the
    parameter is optional already when it is not in "required")."""
    if isinstance(schema, list):
        return [plain_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k == "title" or (k == "default" and v is None):
            continue
        if k == "anyOf" and isinstance(v, list):
            kept = [s for s in v if s != {"type": "null"}]
            if len(kept) == 1:
                out.update(plain_schema(kept[0]))
                continue
            v = kept
        if k in ("properties", "$defs", "definitions") and isinstance(v, dict):
            out[k] = {name: plain_schema(sub) for name, sub in v.items()}  # names, not schema keywords
        else:
            out[k] = plain_schema(v)
    if out.get("type") == "object":
        out.setdefault("properties", {})
    return out

