"""Backtest (backtest.py): a copy of the database without one product, and
the workflow scored against what that product's sponsor chose."""
from __future__ import annotations

import json
import re

import pytest

from endpoint_designer import backtest, llm, query, selection


@pytest.fixture(scope="module")
def without_ebglyss(both_db, tmp_path_factory):
    dst = tmp_path_factory.mktemp("bt") / "without-ebglyss.duckdb"
    return backtest.hide(both_db, dst, "Ebglyss"), dst


def test_the_copy_holds_nothing_of_the_hidden_product(without_ebglyss, both_db):
    hidden, dst = without_ebglyss
    assert hidden.product == "Ebglyss" and "lebrikizumab" in hidden.names and "ADvocate 1" in hidden.names
    assert set(hidden.trials) == {"NCT04146363", "NCT04178967", "NCT04250337"}
    con = query.connect(dst)
    assert not con.execute("SELECT count(*) FROM graph.product WHERE name = 'Ebglyss'").fetchone()[0]
    assert not con.execute("SELECT count(*) FROM graph.trial WHERE trial_id IN (SELECT unnest(?))",
                           [hidden.trials]).fetchone()[0]
    assert not con.execute("SELECT count(*) FROM graph.passage WHERE regexp_matches(text, "
                           "'(?i)lebrikizumab|ebglyss')").fetchone()[0]
    assert not con.execute("SELECT count(*) FROM graph.edge WHERE src_id IN (SELECT unnest(?)) "
                           "OR dst_id IN (SELECT unnest(?))", [hidden.trials, hidden.trials]).fetchone()[0]
    # Everything else is still there, and still answers.
    L = selection.landscape(con, "atopic dermatitis", "IL-13 antibody")
    assert "ECZTRA 1" in L["candidates"][0]["same_class_trials"]
    assert not any(t["trial"].startswith("ADvocate") or t["product"] == "Ebglyss"
               for c in L["candidates"] for t in c["trials"])
    full = query.connect(both_db)
    assert con.execute("SELECT count(*) FROM graph.trial").fetchone()[0] == \
        full.execute("SELECT count(*) FROM graph.trial").fetchone()[0] - 3
    # The truth comes from the full database.
    texts = " ".join(t["registered_text"] for t in hidden.truth)
    assert "IGA" in texts and "EASI-75" in texts


def test_score_agreement_and_leaks(without_ebglyss):
    from endpoint_designer.agent import Advice

    hidden, dst = without_ebglyss
    [case] = [c for c in backtest.cases() if c.id == "bt-ebglyss"]
    con = query.connect(dst)
    pid = con.execute("SELECT passage_id FROM graph.passage LIMIT 1").fetchone()[0]
    good = Advice("b", "m", f"Co-primary IGA 0/1 with a 2-point improvement and EASI-75 at week 16 "
                            f"[passage {pid}].")
    o = backtest.score(case, hidden, good, con)
    assert o.agrees and o.citations_ok and o.leaked == []
    leaky = Advice("b", "m", f"As in ADvocate 1, use IGA at week 16 [passage {pid}].")
    o = backtest.score(case, hidden, leaky, con)
    assert not o.agrees and o.leaked == ["ADvocate 1"]
    assert "mention: EASI-75 | EASI 75 | EASI75" in o.missed


def test_every_case_names_a_product_in_the_database(both_db):
    con = query.connect(both_db)
    for c in backtest.cases():
        assert con.execute("SELECT count(*) FROM graph.product WHERE name = ?", [c.product]).fetchone()[0], c.id
        assert c.must_mention and c.note


def test_eval_backtest_runs_a_case(both_db, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from endpoint_designer.cli import app

    def post(_s, _url, body, _t, _h, **_kw):
        turn = 1 + sum(m["role"] == "assistant" for m in body["messages"])
        if turn == 1:
            return {"content": [{"type": "tool_use", "id": "t1", "name": "find_precedent",
                                 "input": {"measurement": "IGA", "indication": "atopic", "primary_only": True}}],
                    "stop_reason": "tool_use"}
        pid = re.findall(r"passage ([0-9a-f]{16})", json.dumps(body["messages"]))[0]
        return {"content": [{"type": "text", "text": f"Co-primary IGA and EASI-75 at week 16 [passage {pid}]."}],
                "stop_reason": "end_turn"}

    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setenv("DESIGNER_LLM_MODEL", "fake-model")
    monkeypatch.setenv("DESIGNER_LLM_API_KEY", "k")
    r = CliRunner().invoke(app, ["eval", "backtest", "--db", str(both_db), "--only", "ebglyss",
                                 "--out", str(tmp_path / "bt"), "--json"])
    assert r.exit_code == 0, r.output
    report = json.loads(r.output)
    assert report["agrees"] == 1 and report["cases"][0]["product"] == "Ebglyss"
    saved = json.loads((tmp_path / "bt" / "bt-ebglyss.json").read_text())
    assert saved["hidden"]["removed"]["trial"] == 3
    assert (tmp_path / "bt" / "db" / "without-ebglyss.duckdb").exists()
