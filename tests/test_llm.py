"""The model client: provider detection, per-role settings, both wire formats."""
from __future__ import annotations

import json

import pytest

from endpoint_designer import llm

TOOL = {"name": "pick", "description": "pick one", "input_schema": {
    "type": "object", "properties": {"choice": {"type": "string"}}, "required": ["choice"]}}


def test_provider_from_url():
    assert llm.resolve_provider("") == "anthropic"
    assert llm.resolve_provider("https://api.anthropic.com") == "anthropic"
    assert llm.resolve_provider("http://localhost:11434/v1") == "openai"  # Ollama
    assert llm.resolve_provider("https://gw.example.net/llm") == "openai"  # a gateway
    assert llm.resolve_provider("https://x.openai.azure.com/openai") == "azure"
    assert llm.resolve_provider("https://gw.example.net/azure-openai", api_version="2024-10-21") == "azure"
    assert llm.resolve_provider("https://gw.example.net", override="anthropic") == "anthropic"
    with pytest.raises(llm.LLMError):
        llm.resolve_provider("", override="cohere")


def test_role_settings_override_shared_ones():
    env = {"DESIGNER_LLM_API_KEY": "k", "DESIGNER_LLM_MODEL": "claude-sonnet-5-5",
           "DESIGNER_LLM_MODEL_TRIAGE": "apple-on-device", "DESIGNER_LLM_TRIAGE_BASE_URL": "http://localhost:9999/v1"}
    triage = llm.config_for("triage", env=env)
    extract = llm.config_for("extract", env=env)
    assert (triage.model, triage.provider, triage.base_url) == ("apple-on-device", "openai", "http://localhost:9999/v1")
    assert (extract.model, extract.provider, extract.api_key) == ("claude-sonnet-5-5", "anthropic", "k")
    assert llm.config_for("extract", "rules", env=env).is_rules
    assert llm.config_for("extract", env={}).model == llm.DEFAULT_MODEL


class FakeSession:
    def __init__(self, reply: dict, status: int = 200):
        self.reply, self.status, self.sent = reply, status, []

    def post(self, url, json=None, headers=None, timeout=None):  # noqa: A002
        self.sent.append((url, json, headers))
        reply, status = self.reply, self.status

        class R:
            status_code = status
            text = __import__("json").dumps(reply)

            def json(self):
                return reply
        return R()


def test_anthropic_wire_forces_the_tool():
    s = FakeSession({"content": [{"type": "tool_use", "name": "pick", "input": {"choice": "a"}}]})
    cfg = llm.ModelConfig("extract", "claude-sonnet-5-5", "anthropic", "", "key")
    assert llm.call_tool(cfg, system="s", prompt="p", tool=TOOL, session=s) == {"choice": "a"}
    url, body, headers = s.sent[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert body["tool_choice"] == {"type": "tool", "name": "pick"} and headers["x-api-key"] == "key"


def test_openai_wire_and_json_fallback():
    s = FakeSession({"choices": [{"message": {"tool_calls": [
        {"function": {"name": "pick", "arguments": json.dumps({"choice": "b"})}}]}}]})
    cfg = llm.ModelConfig("triage", "llama3.1", "openai", "http://localhost:11434/v1", "")
    assert llm.call_tool(cfg, system="s", prompt="p", tool=TOOL, session=s) == {"choice": "b"}
    assert s.sent[0][0] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in s.sent[0][2]  # a local server needs no key
    assert s.sent[0][1]["stream"] is False  # `fm serve` streams unless told not to
    # A server that can't call tools (an Apple on-device wrapper) answers in text.
    s = FakeSession({"choices": [{"message": {"content": 'Sure: {"choice": "c"}'}, "finish_reason": "stop"}]})
    assert llm.call_tool(cfg, system="s", prompt="p", tool=TOOL, session=s) == {"choice": "c"}


def test_azure_url_and_errors():
    s = FakeSession({"choices": [{"message": {"tool_calls": [{"function": {"arguments": "{}"}}]}}]})
    cfg = llm.ModelConfig("extract", "gpt-5", "azure", "https://x.openai.azure.com", "k", "2024-10-21")
    llm.call_tool(cfg, system="s", prompt="p", tool=TOOL, session=s)
    assert s.sent[0][0] == "https://x.openai.azure.com/openai/deployments/gpt-5/chat/completions?api-version=2024-10-21"
    assert s.sent[0][2]["api-key"] == "k"
    with pytest.raises(llm.LLMError, match="401"):
        llm.call_tool(cfg, system="s", prompt="p", tool=TOOL, session=FakeSession({"error": "bad key"}, 401))
    with pytest.raises(llm.LLMError, match="API key"):
        llm.call_tool(llm.ModelConfig("extract", "m", "anthropic", "", ""), system="s", prompt="p", tool=TOOL)


def test_a_server_that_refuses_tools_is_asked_again_without_them():
    class Refuses(FakeSession):
        def post(self, url, json=None, headers=None, timeout=None):  # noqa: A002
            if "tools" in json:
                self.sent.append((url, dict(json), headers))
                self.reply, self.status = {"error": "tools are not supported"}, 400
            else:
                self.reply, self.status = {"choices": [{"message": {"content": '{"choice": "d"}'}}]}, 200
            return super().post(url, json, headers, timeout)

    s = Refuses({})
    cfg = llm.ModelConfig("triage", "foundation", "openai", "http://localhost:9999/v1", "")
    assert llm.call_tool(cfg, system="s", prompt="p", tool=TOOL, session=s) == {"choice": "d"}
    assert "tools" in s.sent[0][1] and "tools" not in s.sent[-1][1]


def test_dotenv_reads_inline_comments_and_quotes(tmp_path):
    p = tmp_path / ".env"
    p.write_text("# a comment\nDESIGNER_LLM_PROVIDER=auto   # anthropic | openai\n"
                 "export DESIGNER_LLM_MODEL='claude-sonnet-5-5'\nDESIGNER_LLM_API_KEY=\"k#1\"\n")
    assert llm._dotenv(p) == {"DESIGNER_LLM_PROVIDER": "auto", "DESIGNER_LLM_MODEL": "claude-sonnet-5-5",
                              "DESIGNER_LLM_API_KEY": "k#1"}


def test_openai_schema_carries_its_field_order():
    """`fm serve` fills fields alphabetically unless each object lists an x-order."""
    from endpoint_designer.comments import TRIAGE_TOOL

    s = FakeSession({"choices": [{"message": {"content": '{"who_judges": "nobody", "relevant": false}'}}]})
    cfg = llm.ModelConfig("triage", "system", "openai", "http://127.0.0.1:1976/v1", "")
    llm.call_tool(cfg, system="s", prompt="p", tool=TRIAGE_TOOL, session=s)
    params = s.sent[0][1]["tools"][0]["function"]["parameters"]
    assert params["x-order"] == ["who_judges", "relevant"]
    assert "x-order" not in TRIAGE_TOOL["input_schema"]  # the Anthropic wire gets the schema as written


class Flaky:
    """Answers 429, then 529, then a dropped connection, then the reply."""

    def __init__(self):
        self.sent = 0

    def post(self, url, json=None, headers=None, timeout=None):  # noqa: A002
        import requests

        self.sent += 1
        if self.sent == 3:
            raise requests.ConnectionError("reset by peer")
        status = {1: 429, 2: 529}.get(self.sent, 200)

        class R:
            status_code = status
            headers = {"retry-after": "7"} if status == 429 else {}
            text = "slow down"

            def json(self):
                return {"content": [{"type": "tool_use", "input": {"choice": "a"}}]}
        return R()


def test_rate_limits_and_overload_are_waited_out(monkeypatch):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    s = Flaky()
    cfg = llm.ModelConfig("extract", "claude-sonnet-5-5", "anthropic", "", "key")
    assert llm.call_tool(cfg, system="s", prompt="p", tool=TOOL, session=s) == {"choice": "a"}
    assert s.sent == 4 and len(waits) == 3
    assert 7 <= waits[0] <= 7 * 1.25  # Retry-After honoured
    # A request the server refuses outright is not repeated.
    refused = FakeSession({"error": "bad"}, status=400)
    with pytest.raises(llm.LLMError, match="400"):
        llm.call_tool(cfg, system="s", prompt="p", tool=TOOL, session=refused)
    assert len(refused.sent) == 1


def test_concurrency_defaults_to_one_for_a_local_server():
    assert llm.config_for("extract", env={"DESIGNER_LLM_API_KEY": "k"}).concurrency == 4
    assert llm.config_for("triage", env={"DESIGNER_LLM_BASE_URL": "http://127.0.0.1:1976/v1"}).concurrency == 1
    assert llm.config_for("triage", env={"DESIGNER_LLM_BASE_URL": "http://localhost:11434/v1",
                                         "DESIGNER_LLM_TRIAGE_CONCURRENCY": "2"}).concurrency == 2
    with pytest.raises(llm.LLMError, match="whole number"):
        llm.config_for("extract", env={"DESIGNER_LLM_CONCURRENCY": "many"})


def test_cached_model_asks_several_at_once_and_caches(monkeypatch, tmp_path):
    import threading
    import time

    from endpoint_designer.cache import Cache

    lock, now, most = threading.Lock(), [0], [0]

    def fake(cfg, *, system, prompt, tool, max_tokens=0, **kw):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        time.sleep(0.05)
        with lock:
            now[0] -= 1
        return {"choice": prompt}

    monkeypatch.setattr(llm, "call_tool", fake)
    cfg = llm.ModelConfig("extract", "m", "anthropic", "", "key", concurrency=4)
    model = llm.CachedModel(cfg, Cache(tmp_path))
    prompts = [f"p{i}" for i in range(12)]
    ask = lambda p: model.ask(system="s", prompt=p, tool=TOOL)  # noqa: E731
    assert [a["choice"] for a in model.map(ask, prompts)] == prompts  # in order
    assert most[0] == 4
    monkeypatch.setattr(llm, "call_tool", lambda *a, **k: pytest.fail("cached"))
    offline = llm.CachedModel(cfg, Cache(tmp_path), offline=True)
    assert offline.map(lambda p: offline.ask(system="s", prompt=p, tool=TOOL), prompts) == model.map(ask, prompts)
    assert offline.ask(system="s", prompt="new", tool=TOOL) is None and offline.skipped_offline == 1


def test_an_azure_gateway_without_an_api_version_says_what_to_set():
    hint = llm._azure_hint("https://gw.example.net/azure-openai/chat/completions", 404)
    assert "DESIGNER_LLM_API_VERSION" in hint
    assert llm._azure_hint("https://gw.example.net/azure-openai/openai/deployments/m/chat/completions"
                           "?api-version=2024-10-21", 404) == ""
    assert llm._azure_hint("https://gw.example.net/v1/chat/completions", 404) == ""
    cfg = llm.config_for("advise", env={"DESIGNER_LLM_BASE_URL": "https://gw.example.net/azure-openai",
                                        "DESIGNER_LLM_API_VERSION": "2024-10-21", "DESIGNER_LLM_MODEL": "m"})
    assert cfg.provider == "azure"
