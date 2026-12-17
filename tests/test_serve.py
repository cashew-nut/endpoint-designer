"""A local model server is started at the first model call inside `serving`,
and stopped at its end; nothing is started when one already answers, when the
model isn't local, or when serving is turned off."""
import socket
import sys

import pytest

from endpoint_designer import llm, serve


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# Stands in for afm: anything that answers HTTP on the port.
FAKE = f"{sys.executable} -m http.server {{port}} --bind 127.0.0.1"


def _cfg(model: str, url: str, role: str = "triage") -> llm.ModelConfig:
    return llm.ModelConfig(role, model, "openai", url, "")


def test_the_apple_model_is_served_by_afm_or_fm():
    env: dict[str, str] = {}
    afm = serve.plan_for(_cfg("foundation", "http://localhost:9999/v1"), env)
    assert (afm.host, afm.port, afm.command) == ("localhost", 9999, ("afm",))
    assert serve.plan_for(_cfg("foundation", "http://127.0.0.1:8080/v1"), env).command == ("afm", "--port", "8080")
    assert serve.plan_for(_cfg("system", "http://127.0.0.1:1976/v1"), env).command == ("fm", "serve")
    assert serve.plan_for(_cfg("foundation", "http://localhost:1976/v1"), env).command == ("fm", "serve")
    # A local server it doesn't know: nothing to run, unless told what.
    assert serve.plan_for(_cfg("qwen3:14b", "http://localhost:11434/v1"), env).command == ()
    told = {"DESIGNER_LLM_SERVE": "ollama serve"}
    assert serve.plan_for(_cfg("qwen3:14b", "http://localhost:11434/v1"), told).command == ("ollama", "serve")


def test_nothing_to_serve_for_a_hosted_model_rules_or_when_off():
    assert serve.plan_for(_cfg("claude-sonnet-5-5", "https://gateway.example.com/v1"), {}) is None
    assert serve.plan_for(llm.ModelConfig("extract", "claude-sonnet-5-5", "anthropic", "", "k"), {}) is None
    assert serve.plan_for(llm.ModelConfig("triage", llm.RULES, llm.RULES, "", ""), {}) is None
    cfg = _cfg("foundation", "http://localhost:9999/v1")
    assert serve.plan_for(cfg, {"DESIGNER_LLM_SERVE": "off"}) is None
    assert serve.plan_for(cfg, {"DESIGNER_LLM_TRIAGE_SERVE": "off"}) is None
    assert serve.plan_for(_cfg("foundation", "http://localhost:9999/v1", "extract"),
                          {"DESIGNER_LLM_TRIAGE_SERVE": "off"}) is not None


def test_started_at_the_first_call_and_stopped_at_the_end():
    port = _free_port()
    cfg = _cfg("foundation", f"http://127.0.0.1:{port}/v1")
    logs: list[str] = []
    serve.ensure(cfg)  # outside `serving`: does nothing
    assert not serve.is_up("127.0.0.1", port)
    with serve.serving(log=logs.append, env={"DESIGNER_LLM_SERVE": FAKE}):
        assert not serve.is_up("127.0.0.1", port)  # nothing until a call
        serve.ensure(cfg)
        assert serve.is_up("127.0.0.1", port)
        serve.ensure(cfg)  # once only
    assert not serve.is_up("127.0.0.1", port)
    assert sum("starting" in m for m in logs) == 1
    assert any("stopped" in m for m in logs)


def test_a_server_already_running_is_used_and_left_running():
    port = _free_port()
    cfg = _cfg("foundation", f"http://127.0.0.1:{port}/v1")
    with serve.serving(log=lambda _m: None, env={"DESIGNER_LLM_SERVE": FAKE}):
        serve.ensure(cfg)  # this outer block started it
        logs: list[str] = []
        with serve.serving(log=logs.append, env={"DESIGNER_LLM_SERVE": FAKE}):
            serve.ensure(cfg)
        assert logs == []
        assert serve.is_up("127.0.0.1", port)


def test_a_missing_server_is_said_once_and_its_calls_fail_at_once():
    port = _free_port()
    cfg = _cfg("foundation", f"http://127.0.0.1:{port}/v1")
    logs: list[str] = []
    with serve.serving(log=logs.append, env={"DESIGNER_LLM_SERVE": "no-such-server-xyz --port {port}"}):
        for _ in range(3):
            with pytest.raises(llm.LLMError, match="no model server"):
                llm.call_tool(cfg, system="s", prompt="p", tool={"name": "t", "input_schema": {}})
    assert len(logs) == 1 and "isn't installed" in logs[0]


def test_a_server_that_exits_is_reported_with_its_output():
    port = _free_port()
    logs: list[str] = []
    crash = f"{sys.executable} -c \"import sys; print('model not available'); sys.exit(3)\""
    with serve.serving(log=logs.append, env={"DESIGNER_LLM_SERVE": crash}), pytest.raises(llm.LLMError):
        serve.ensure(_cfg("foundation", f"http://127.0.0.1:{port}/v1"))
    assert any("exited (3)" in m and "model not available" in m for m in logs)
