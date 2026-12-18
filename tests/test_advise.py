"""The headless workflow runner (agent.py) and its evaluation (adviseeval.py),
with a scripted model in place of a real one."""
from __future__ import annotations

import json
import re

import pytest

from endpoint_designer import adviseeval, agent, llm, query, workflow

PASSAGE_IN_TOOL = re.compile(r"passage ([0-9a-f]{16})")


def _script(wire: str):
    """A fake llm._post: resolve the brief, find IGA precedent, then answer
    citing a passage and a number from what the tools returned."""
    seen: list[dict] = []

    def post(_session, url, body, _timeout, headers, **_kw):
        seen.append({"url": url, "body": json.loads(json.dumps(body)), "headers": headers})
        turn = 1 + sum(m["role"] == "assistant" for m in body["messages"])
        tool_text = json.dumps(body["messages"])
        if turn == 1:
            name, args = "resolve_brief", {"indication": "atopic dermatitis", "drug_class": "IL-13 antibody"}
        elif turn == 2:
            name, args = "find_precedent", {"measurement": "IGA", "indication": "atopic", "primary_only": True}
        else:
            pid = PASSAGE_IN_TOOL.findall(tool_text)[0]
            answer = (f"Recommendation: IGA 0 or 1 with a 2-point improvement at week 16 [passage {pid}]. "
                      "The placebo rate was 999.5% (made up).")
            if wire == "anthropic":
                return {"content": [{"type": "text", "text": answer}], "stop_reason": "end_turn"}
            return {"choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
        if wire == "anthropic":
            return {"content": [{"type": "text", "text": "Looking."},
                                {"type": "tool_use", "id": f"tu{turn}", "name": name, "input": args}],
                    "stop_reason": "tool_use"}
        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call{turn}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]}, "finish_reason": "tool_calls"}]}

    return post, seen


@pytest.mark.parametrize("wire", ["anthropic", "openai"])
def test_the_runner_calls_tools_until_the_model_answers(both_db, monkeypatch, wire):
    post, seen = _script(wire)
    monkeypatch.setattr(llm, "_post", post)
    env = {"DESIGNER_LLM_MODEL": "m", "DESIGNER_LLM_API_KEY": "k"}
    if wire == "openai":
        env["DESIGNER_LLM_BASE_URL"] = "https://gateway.example/v1"
    cfg = llm.config_for("advise", env=env)
    a = agent.run(both_db, workflow.brief("atopic dermatitis", "IL-13 antibody"), cfg)

    assert a.stopped == "answered" and a.error is None
    assert [c.tool for c in a.calls] == ["resolve_brief", "find_precedent"]
    assert not any(c.error for c in a.calls)
    assert "il13_inhibitor" in a.tool_text[0]
    assert "[passage " in a.answer
    first = seen[0]["body"]
    if wire == "anthropic":
        assert first["system"] == workflow.WORKFLOW
        assert {t["name"] for t in first["tools"]} >= {"resolve_brief", "endpoint_landscape", "check_design"}
        last = seen[-1]["body"]["messages"]
        assert last[-1]["content"][0]["type"] == "tool_result"
    else:
        assert first["messages"][0] == {"role": "system", "content": workflow.WORKFLOW}
        assert seen[0]["url"] == "https://gateway.example/v1/chat/completions"
        assert seen[-1]["body"]["messages"][-1]["role"] == "tool"


def test_the_runner_asks_for_an_answer_when_out_of_turns(both_db, monkeypatch):
    calls = []

    def post(_s, _url, body, _t, _h, **_kw):
        calls.append("tool_choice" not in body)
        assert body["tools"]  # declared on every call: the conversation holds tool_use blocks
        if "tool_choice" in body:
            return {"content": [{"type": "text", "text": "Answer from what I have."}], "stop_reason": "end_turn"}
        return {"content": [{"type": "tool_use", "id": f"t{len(calls)}", "name": "describe_database", "input": {}}],
                "stop_reason": "tool_use"}

    monkeypatch.setattr(llm, "_post", post)
    cfg = llm.config_for("advise", env={"DESIGNER_LLM_MODEL": "m", "DESIGNER_LLM_API_KEY": "k"})
    a = agent.run(both_db, "Indication: COPD.", cfg, max_turns=2)
    assert calls == [True, True, False]
    assert a.stopped == "max_turns" and a.answer == "Answer from what I have."


def test_the_runner_needs_a_model(both_db):
    with pytest.raises(llm.LLMError, match="needs a model"):
        agent.run(both_db, "x", llm.config_for("advise", "rules"))


def test_numbers_and_citations_are_checked_against_the_tool_answers(both_db):
    import duckdb

    con = duckdb.connect(str(both_db), read_only=True)
    pid = con.execute("SELECT passage_id FROM graph.passage LIMIT 1").fetchone()[0]
    sc = adviseeval.Scenario("t", "pick", "atopic dermatitis", "IL-13 antibody", "which?",
                             must_mention=[["IGA", "vIGA"], ["week 16", "16 weeks"]],
                             must_flag=[["co-primary"]])
    good = agent.Advice("b", "m", f"Use IGA 0/1 at week 16, 37.9% vs 10.3% [passage {pid}]; EU wants a "
                                  "co-primary. NCT02277743 ran in 2016.",
                        tool_text=["placebo 10.3 ... active 37.94 ..."])
    s = adviseeval.score(sc, good, con, [])
    assert s.citations_ok and s.cited == 1 and s.missing_passages == []
    assert s.numbers == 2 and s.unsupported_numbers == []  # 16 is a week, NCT id and year are left out
    assert s.passed

    bad = agent.Advice("b", "m", "Use IGA [passage 0000000000000000] [passages abcdefabcdefabcd, "
                                 f"{pid}] with 41.2% response.", tool_text=["41.25"])
    s = adviseeval.score(sc, bad, con, [])
    assert not s.citations_ok and s.missing_passages == ["0000000000000000", "abcdefabcdefabcd"]
    assert s.cited == 3
    assert s.unsupported_numbers == []  # 41.25 rounds to 41.2
    assert s.missed == ["mention: week 16 | 16 weeks", "flag: co-primary"] and not s.passed

    out = adviseeval.Scenario("o", "pick", "plaque psoriasis", None, "which?", abstain=True)
    _, phrases = adviseeval.scenarios()
    declined = agent.Advice("b", "m", "Plaque psoriasis is not in the database, so I can't advise from precedent.")
    assert adviseeval.score(out, declined, con, phrases).passed
    answered = agent.Advice("b", "m", "Use PASI 90 at week 16.")
    assert not adviseeval.score(out, answered, con, phrases).passed


def test_whole_words_for_short_terms():
    assert adviseeval._has("median OS was longer", ["OS"])
    assert not adviseeval._has("the dose was chosen", ["OS"])
    assert adviseeval._has("vIGA-AD at week 16", ["IGA", "vIGA"])


def test_the_scenarios_cover_every_job_and_indication():
    briefs, phrases = adviseeval.scenarios()
    assert len(briefs) == 14 and phrases
    assert {b.job for b in briefs} == {"pick", "confirm", "choose"}
    assert sum(b.abstain for b in briefs) == 2
    assert {b.indication for b in briefs if not b.abstain} == {"atopic dermatitis", "COPD",
                                                               "non-small cell lung cancer"}
    assert all(b.must_mention for b in briefs if not b.abstain)


def test_eval_advise_scores_and_saves_each_answer(both_db, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from endpoint_designer.cli import app

    post, _ = _script("anthropic")
    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setenv("DESIGNER_LLM_MODEL", "fake-model")
    monkeypatch.setenv("DESIGNER_LLM_API_KEY", "k")
    r = CliRunner().invoke(app, ["eval", "advise", "--db", str(both_db), "--only", "ad-il13",
                                 "--out", str(tmp_path / "out"), "--json"])
    assert r.exit_code == 0, r.output
    report = json.loads(r.output)
    [s] = report["scenarios"]
    assert s["id"] == "ad-il13-pick" and s["citations_ok"] and s["tool_calls"] == 2
    assert s["unsupported_numbers"] == ["999.5"]
    saved = json.loads((tmp_path / "out" / "ad-il13-pick.json").read_text())
    assert saved["advice"]["calls"][0]["tool"] == "resolve_brief"


def test_openai_wire_gets_plain_tool_schemas():
    mcp_style = {"type": "object", "title": "args", "required": ["measurement"], "properties": {
        "measurement": {"type": "string", "title": "Measurement"},
        "title": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "title": "Title",
                  "description": "a parameter named like a keyword"},
        "levels": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}], "default": None}}}
    assert agent.plain_schema(mcp_style) == {"type": "object", "required": ["measurement"], "properties": {
        "measurement": {"type": "string"},
        "title": {"type": "string", "description": "a parameter named like a keyword"},
        "levels": {"type": "array", "items": {"type": "string"}}}}
    assert agent.plain_schema({"type": "object", "title": "x"}) == {"type": "object", "properties": {}}


def test_eval_advise_shows_why_a_run_stopped(both_db, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from endpoint_designer.cli import app

    def refuse(*_a, **_kw):
        raise llm.LLMError("400 from the gateway: tools[3].function.parameters is not valid")

    monkeypatch.setattr(llm, "_post", refuse)
    monkeypatch.setenv("DESIGNER_LLM_MODEL", "fake-model")
    monkeypatch.setenv("DESIGNER_LLM_API_KEY", "k")
    r = CliRunner().invoke(app, ["eval", "advise", "--db", str(both_db), "--only", "ad-",
                                 "--out", str(tmp_path / "out")])
    assert r.exit_code == 1
    out = " ".join(r.output.split())  # rich wraps at the test terminal's width
    assert "tools[3].function.parameters is not valid" in out
    assert "stopping here" in out and out.count("the run stopped") == 2 and "errors 2" in out


def test_an_answer_cut_off_is_continued_and_tokens_are_counted(both_db, monkeypatch):
    replies = iter([
        {"content": [{"type": "tool_use", "id": "t1", "name": "describe_database", "input": {}}],
         "stop_reason": "tool_use", "usage": {"input_tokens": 1000, "output_tokens": 50}},
        {"content": [{"type": "text", "text": "Recommendation: IGA at"}], "stop_reason": "max_tokens",
         "usage": {"input_tokens": 3000, "output_tokens": 16000}},
        {"content": [{"type": "text", "text": " week 16."}], "stop_reason": "end_turn",
         "usage": {"input_tokens": 3100, "output_tokens": 10}},
    ])
    sent = []

    def post(_s, _url, body, _t, _h, **_kw):
        sent.append(json.loads(json.dumps(body)))
        return next(replies)

    monkeypatch.setattr(llm, "_post", post)
    cfg = llm.config_for("advise", env={"DESIGNER_LLM_MODEL": "m", "DESIGNER_LLM_API_KEY": "k"})
    a = agent.run(both_db, "Indication: atopic dermatitis.", cfg)
    assert a.answer == "Recommendation: IGA at week 16." and a.stopped == "answered"
    assert sent[2]["messages"][-1] == {"role": "user", "content": "Continue exactly where you stopped, "
                                                                  "without repeating anything."}
    assert sent[2]["tool_choice"] == {"type": "none"}
    assert (a.input_tokens, a.output_tokens) == (7100, 16060)


def test_old_tool_results_make_way_for_new_ones():
    results = [{"role": "tool", "content": "a" * 1000}, {"role": "tool", "content": "b" * 1000},
               {"role": "tool", "content": "c" * 1000}]
    agent._elide(results, 2500)
    assert results[0]["content"] == agent.ELIDED and results[1]["content"] == "b" * 1000
    agent._elide(results, 10)
    assert results[1]["content"] == agent.ELIDED and results[2]["content"] == "c" * 1000  # the newest stays


def test_citations_count_however_the_model_writes_them(both_db):
    con = query.connect(both_db)
    a, b = [r[0] for r in con.execute("SELECT passage_id FROM graph.passage ORDER BY passage_id LIMIT 2").fetchall()]
    answer = f"IGA at week 16 (passage: {a}); EASI-75 `{b}` and [passage {a}]."
    assert adviseeval.cited(answer) == [a, b]
    sc = adviseeval.Scenario("s", "pick", "atopic dermatitis", None, "which?", must_mention=[["IGA"]])
    s = adviseeval.score(sc, agent.Advice("b", "m", answer), con, [])
    assert s.citations_ok and s.cited == 2


def test_eval_advise_rescores_saved_answers_without_a_model(both_db, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from endpoint_designer.cli import app

    post, _ = _script("anthropic")
    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setenv("DESIGNER_LLM_MODEL", "fake-model")
    monkeypatch.setenv("DESIGNER_LLM_API_KEY", "k")
    args = ["eval", "advise", "--db", str(both_db), "--only", "ad-il13", "--out", str(tmp_path / "out"), "--json"]
    assert CliRunner().invoke(app, args).exit_code == 0

    def no_model(*_a, **_kw):
        raise AssertionError("the model was called")

    monkeypatch.setattr(llm, "_post", no_model)
    for flag in ("--rescore", "--resume"):
        r = CliRunner().invoke(app, [*args, flag])
        assert r.exit_code == 0, r.output
        [s] = json.loads(r.output)["scenarios"]
        assert s["id"] == "ad-il13-pick" and s["citations_ok"] and s["tool_calls"] == 2
    # Saved again in the same shape, so it can be scored again.
    saved = json.loads((tmp_path / "out" / "ad-il13-pick.json").read_text())
    assert saved["advice"]["calls"][0]["tool"] == "resolve_brief"
    r = CliRunner().invoke(app, [*args[:5], "copd-", *args[6:], "--rescore"])
    assert r.exit_code == 0 and json.loads(r.output)["scenarios"] == []


def test_a_brief_stops_calling_tools_at_the_budget(both_db, monkeypatch):
    def post(_s, _url, body, _t, _h, **_kw):
        if not body.get("tools") or body.get("tool_choice", {}).get("type") == "none":
            return {"content": [{"type": "text", "text": "Answer from what I have."}], "stop_reason": "end_turn"}
        n = sum(m["role"] == "assistant" for m in body["messages"])
        return {"content": [{"type": "tool_use", "id": f"t{n}{i}", "name": "describe_database", "input": {}}
                            for i in range(3)], "stop_reason": "tool_use"}

    monkeypatch.setattr(llm, "_post", post)
    cfg = llm.ModelConfig(role="advise", model="m", provider="anthropic", base_url="", api_key="k")
    a = agent.run(both_db, "brief", cfg, max_tool_calls=7)
    assert len(a.calls) == 9 and a.answer == "Answer from what I have." and a.stopped == "max_turns"
