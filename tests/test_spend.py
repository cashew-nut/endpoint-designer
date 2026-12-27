"""Model spend: tokens per call against the limit, thinking models, the
budget that stops a run, and the estimate made before one."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from endpoint_designer import comments, llm, spend
from endpoint_designer.cache import Cache

TOOL = {"name": "pick", "description": "pick one", "input_schema": {
    "type": "object", "properties": {"choice": {"type": "string"}}, "required": ["choice"]}}
FIXTURES = Path(__file__).parent / "fixtures" / "cache"
RINVOQ = FIXTURES / "ema_report" / "rinvoq-h-c-004760-x-0006-g-epar-assessment-report-variation_en.pdf"


class Server:
    """A fake model server: replies in turn (the last one repeats), each a
    (status, body) or a body."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def post(self, url, json=None, headers=None, timeout=None):  # noqa: A002
        self.sent.append(__import__("copy").deepcopy(json))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        status, body = reply if isinstance(reply, tuple) else (200, reply)

        class R:
            status_code = status
            text = __import__("json").dumps(body)
            headers = {}

            def json(self):
                return body
        return R()


def thinker(finish="length", answer=None, reasoning=100, out=100, prompt=400):
    """An OpenAI-wire reply from a model that thinks first."""
    msg = {"content": None, "reasoning_content": "Let me think. " * 30}
    if answer is not None:
        msg["tool_calls"] = [{"function": {"name": "pick", "arguments": json.dumps(answer)}}]
    return {"choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": out,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}


def cfg(model="hosted-thinker", thinking="", base="https://models.example.com/v1", role="extract"):
    return llm.ModelConfig(role, model, "openai", base, "k", thinking=thinking)


def test_usage_on_both_wires():
    u = spend.Usage(limit=100)
    spend.read_usage(thinker(), "openai", u)
    assert (u.input, u.output, u.thinking, u.stop, u.ran_out, u.share) == (400, 100, 100, "length", True, 1.0)
    u = spend.Usage(limit=800)
    spend.read_usage({"content": [{"type": "tool_use", "input": {}}], "stop_reason": "tool_use",
                      "usage": {"input_tokens": 900, "cache_read_input_tokens": 100, "output_tokens": 60}},
                     "anthropic", u)
    assert (u.input, u.cached_input, u.output, u.ran_out) == (1000, 100, 60, False)
    u = spend.Usage()
    spend.read_usage({"choices": [{"message": {}}], "usage": {"prompt_tokens": 1, "cost": 0.25}}, "openai", u)
    assert u.cost == 0.25  # a gateway that prices the call itself


def test_running_out_while_thinking_says_so_with_the_numbers():
    s = Server(thinker())
    with pytest.raises(llm.LLMError) as e:
        llm.call_tool(cfg(), system="s", prompt="p", tool=TOOL, max_tokens=100, session=s)
    msg = str(e.value)
    assert "used 100 of 100 output tokens, 100 of them thinking" in msg
    assert "DESIGNER_LLM_THINKING=off" in msg


def test_thinking_off_asks_the_server_not_to_think_and_copes_if_it_refuses():
    s = Server(thinker(finish="tool_calls", answer={"choice": "a"}, reasoning=0, out=12))
    assert llm.call_tool(cfg(thinking="off"), system="s", prompt="p", tool=TOOL, session=s) == {"choice": "a"}
    assert s.sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert s.sent[0]["thinking"] == {"type": "disabled"}
    # A server that doesn't know those switches: asked again without them.
    s = Server((400, {"error": "Unrecognized request argument supplied: chat_template_kwargs"}),
               thinker(finish="tool_calls", answer={"choice": "b"}, reasoning=0, out=12))
    assert llm.call_tool(cfg(thinking="off"), system="s", prompt="p", tool=TOOL, session=s) == {"choice": "b"}
    assert "chat_template_kwargs" not in s.sent[1] and "thinking" not in s.sent[1]
    # Ollama reads reasoning_effort instead: sent to a server on this machine, and only there.
    s = Server((400, {"error": "unknown field reasoning_effort"}),
               thinker(finish="tool_calls", answer={"choice": "b"}, reasoning=0, out=12))
    local = cfg(thinking="off", base="http://localhost:11434/v1")
    assert llm.call_tool(local, system="s", prompt="p", tool=TOOL, session=s) == {"choice": "b"}
    assert s.sent[0]["reasoning_effort"] == "none" and "reasoning_effort" not in s.sent[1]
    s = Server(thinker(finish="tool_calls", answer={"choice": "b"}, reasoning=0, out=12))
    llm.call_tool(cfg(thinking="off"), system="s", prompt="p", tool=TOOL, session=s)
    assert "reasoning_effort" not in s.sent[0]
    # Not asked for: nothing extra is sent.
    s = Server(thinker(finish="tool_calls", answer={"choice": "c"}))
    llm.call_tool(cfg(), system="s", prompt="p", tool=TOOL, session=s)
    assert "chat_template_kwargs" not in s.sent[0]


def test_thinking_tokens_raise_every_limit():
    env = {"DESIGNER_LLM_MODEL": "hosted-thinker", "DESIGNER_LLM_BASE_URL": "https://models.example.com/v1",
           "DESIGNER_LLM_THINKING": "4000", "DESIGNER_LLM_TRIAGE_THINKING": "off"}
    c = llm.config_for("extract", env=env)
    assert c.thinking_tokens == 4000 and llm.config_for("triage", env=env).thinking_off
    s = Server(thinker(finish="tool_calls", answer={"choice": "a"}))
    llm.call_tool(c, system="s", prompt="p", tool=TOOL, max_tokens=100, session=s)
    assert s.sent[0]["max_tokens"] == 4100
    with pytest.raises(llm.LLMError):
        llm.config_for("extract", env={**env, "DESIGNER_LLM_THINKING": "lots"})


def test_newest_claude_models_get_the_tool_asked_for_not_forced():
    refused = (400, {"error": {"message": "tool_choice: type \"tool\" and \"any\" are not supported for this model."}})
    ok = {"content": [{"type": "tool_use", "name": "pick", "input": {"choice": "a"}}], "stop_reason": "tool_use",
          "usage": {"input_tokens": 50, "output_tokens": 10}}
    s = Server(refused, ok)
    c = llm.ModelConfig("extract", "claude-sonnet-5-5", "anthropic", "", "key")
    assert llm.call_tool(c, system="s", prompt="p", tool=TOOL, session=s) == {"choice": "a"}
    assert s.sent[1]["tool_choice"] == {"type": "auto"} and "pick tool" in s.sent[1]["messages"][0]["content"]


def test_every_call_is_logged_against_its_limit_and_the_budget(tmp_path):
    lines = []
    m = spend.Meter(budget=1.0, log=lines.append, ledger=tmp_path / "usage" / "run.jsonl",
                    env={"DESIGNER_LLM_PRICE_INPUT": "1", "DESIGNER_LLM_PRICE_OUTPUT": "10"})
    s = Server(thinker(finish="tool_calls", answer={"choice": "a"}, out=95, reasoning=80))
    with spend.metering(m):
        llm.call_tool(cfg(), system="s", prompt="p", tool=TOOL, max_tokens=100, session=s)
    assert lines == [("model extract #1  in 400  out 95 of 100 (thinking 80)  95%  near limit  stop tool_calls  "
                      "$0.0014  run $0.0014 of $1.00")]
    assert m.spent == pytest.approx((400 * 1 + 95 * 10) / 1e6)
    rec = json.loads((tmp_path / "usage" / "run.jsonl").read_text())
    assert (rec["output"], rec["limit"], rec["ok"]) == (95, 100, True)
    assert spend.history(tmp_path) == {("extract", "hosted-thinker"): 0.95}
    assert any("1 calls" in line or "1 calls," in line for line in m.summary())


def test_the_budget_stops_calls_before_they_are_made(model_cache):
    # $10 per million output tokens: each call may cost up to ~$0.008; the budget fits a couple.
    m = spend.Meter(budget=0.02, env={"DESIGNER_LLM_PRICE_INPUT": "1", "DESIGNER_LLM_PRICE_OUTPUT": "10"})
    s = Server(thinker(finish="tool_calls", answer={"choice": "a"}, out=700, prompt=1000))
    model = llm.CachedModel(cfg(), model_cache)
    llm._local.session = s  # the per-thread session call_tool uses
    try:
        with spend.metering(m):
            answers = [model.ask(system="s", prompt=f"p{i}", tool=TOOL, max_tokens=800) for i in range(10)]
    finally:
        del llm._local.session
    made = len(s.sent)
    assert 0 < made < 10 and answers[:made] == [{"choice": "a"}] * made
    assert answers[made:] == [None] * (10 - made) and model.skipped_budget == 10 - made
    assert m.spent <= 0.02 and m.stopped.startswith("budget reached")


def test_a_role_whose_calls_all_run_out_is_stopped(model_cache):
    m = spend.Meter()
    s = Server(thinker())
    model = llm.CachedModel(cfg(), model_cache)
    llm._local.session = s
    try:
        with spend.metering(m):
            for i in range(12):
                model.ask(system="s", prompt=f"p{i}", tool=TOOL, max_tokens=100)
    finally:
        del llm._local.session
    assert len(s.sent) == spend.TRUNCATED_STOP and model.skipped_budget == 12 - spend.TRUNCATED_STOP
    assert "DESIGNER_LLM_THINKING" in m.halted["extract"]


def test_a_budget_needs_a_price():
    m = spend.Meter(budget=50, env={})
    with pytest.raises(llm.LLMError, match="DESIGNER_LLM_PRICE_INPUT"):
        m.check([cfg()])
    m.check([cfg(model="claude-sonnet-5-5"), cfg(base="http://localhost:11434/v1"), None])  # known, or free


@pytest.fixture()
def model_cache(tmp_path) -> Cache:
    root = tmp_path / "cache"
    (root / "ema_report").mkdir(parents=True)
    shutil.copy(RINVOQ, root / "ema_report" / RINVOQ.name)
    return Cache(root)


def test_estimate_counts_calls_and_makes_none(model_cache, monkeypatch):
    monkeypatch.setattr(llm, "call_tool", lambda *a, **k: pytest.fail("no calls in an estimate"))
    monkeypatch.setenv("DESIGNER_LLM_API_KEY", "test")
    est = spend.Estimate()
    reader = comments.CommentReader(model_cache, model="claude-sonnet-5-5", estimate=est)
    doc = comments.RegulatorDoc(model_cache.entry("ema_report", RINVOQ.stem, "pdf"), "EMA", "variation_report",
                                "R", "")
    assert reader.read(doc, {"easi": ["EASI"]}, {}) == []
    planned = est.roles["extract"]
    assert planned.calls == reader.stats.candidates > 0 and planned.limit == 800 * planned.calls
    lines, fits = est.report(50.0, {})
    assert fits and lines[-1].startswith("budget $50.00")
    # Asked twice (as the abstracts' prefetch does), counted once.
    reader.read(doc, {"easi": ["EASI"]}, {})
    assert est.roles["extract"].calls == planned.calls


def test_the_build_reports_its_steps(fixture_cache, tmp_path):
    from endpoint_designer.build import build
    from endpoint_designer.scope import get_scope

    seen = []
    build(get_scope("dupixent"), Cache(fixture_cache), tmp_path / "p.duckdb", offline=True, model="rules",
          step=lambda what, total: seen.append((what, total)))
    total = seen[0][1]
    assert len(seen) == total and {t for _, t in seen} == {total}  # one call per step, one total
    assert seen[0][0].endswith(": Dupixent") and seen[-1][0] == "search embeddings"


def test_a_build_redraws_the_atlases_drawn_from_its_database(built_db, tmp_path):
    from endpoint_designer import graph, query

    con = query.connect(built_db)
    page, _ = graph.write_atlas(con, built_db, tmp_path / "graph-dupilumab.html", "dupilumab")
    con.close()
    src = graph.atlas_source(page)
    assert src == {"db": str(built_db.resolve()), "focus": "dupilumab", "indication": None, "secondary": False}
    other = tmp_path / "graph-elsewhere.html"  # drawn from another database: left alone
    other.write_text(page.read_text().replace(str(built_db.resolve()), "/elsewhere/x.duckdb"))
    (tmp_path / "graph-all.html").write_text("<html><head></head></html>")  # drawn before pages said how
    (tmp_path / "graph-old.html").write_text("<html><head></head></html>")
    page.write_text(page.read_text().replace("</body>", "STALE</body>"))
    said = []
    written = graph.refresh_atlases(built_db, tmp_path, log=said.append)
    assert sorted(p.name for p in written) == ["graph-all.html", "graph-dupilumab.html"]
    assert graph.atlas_source(page)["focus"] == "dupilumab" and graph.atlas_source(tmp_path / "graph-all.html")
    assert "STALE" not in page.read_text() and said and "graph-old.html" in said[0]
    # No atlas yet: the whole graph is drawn.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert [p.name for p in graph.refresh_atlases(built_db, empty)] == ["graph-all.html"]
