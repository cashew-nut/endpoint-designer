"""Regulator comments: passages from assessment reports, the rules baseline,
a model's answers held to a verbatim quote, and the cache that makes
rebuilds free."""
from __future__ import annotations

import shutil
from pathlib import Path

import duckdb
import pytest

from endpoint_designer import comments, llm, query
from endpoint_designer.cache import Cache
from endpoint_designer.parse import regulator
from endpoint_designer.scope import get_scope

FIXTURES = Path(__file__).parent / "fixtures" / "cache"
RINVOQ = FIXTURES / "ema_report" / "rinvoq-h-c-004760-x-0006-g-epar-assessment-report-variation_en.pdf"


def test_passages_and_rules_triage():
    ps = regulator.pdf_passages(RINVOQ.read_bytes())
    judged = [p for p in ps if regulator.is_regulator_judgement(p.text)]
    agreed = next(p for p in judged if "agreed by the CHMP" in p.text)
    assert regulator.judgement_sentence(agreed.text).endswith("is therefore agreed by the CHMP.")
    assert regulator.rules_stance("the inclusion of all of them in section 5.1 was not endorsed by the CHMP") == "concern"
    assert regulator.rules_stance("the CHMP requested the MAH to complement presentation") == "requested_change"
    assert regulator.rules_stance("Evaluation of the mean percent change is agreed by the CHMP.") == "accepted"


def test_quote_must_be_verbatim():
    passage = "The CHMP considered the vIGA-AD 0/1 co-primary endpoint   acceptable for this population."
    assert regulator.quote_in("the vIGA-AD 0/1 co-primary endpoint acceptable", passage)
    assert not regulator.quote_in("the vIGA-AD 0/1 endpoint was fully validated", passage)
    assert not regulator.quote_in("CHMP", passage)  # too short to mean anything


def test_rules_comments_in_the_graph(ad_db):
    con = duckdb.connect(str(ad_db), read_only=True)
    rows = query.comments(con, product="upadacitinib")
    assert rows and all(r.method == "rules" and r.agency == "EMA" for r in rows)
    easi = [r for r in rows if r.measurement_id == "easi" and r.stance == "accepted"]
    assert any("agreed by the CHMP" in r.quote for r in easi)
    # Every comment's quote is in its passage, and every comment has its STATES edge.
    bad = con.execute("""
        SELECT count(*) FROM graph.comment c JOIN graph.passage p USING (passage_id)
        WHERE NOT contains(p.text, c.quote)""").fetchone()[0]
    assert bad == 0
    assert con.execute("""SELECT count(*) FROM graph.comment c WHERE NOT EXISTS (
        SELECT 1 FROM graph.edge e WHERE e.rel = 'STATES' AND e.dst_id = c.comment_id)""").fetchone()[0] == 0


@pytest.fixture()
def model_cache(tmp_path) -> Cache:
    root = tmp_path / "cache"
    (root / "ema_report").mkdir(parents=True)
    shutil.copy(RINVOQ, root / "ema_report" / RINVOQ.name)
    return Cache(root)


def test_model_answers_are_quote_checked_and_cached(model_cache, monkeypatch):
    calls = []

    def fake(cfg, *, system, prompt, tool, max_tokens=0, **kw):
        calls.append(prompt)
        passage = prompt.split("):\n", 1)[1]
        if "agreed by the CHMP" in passage:
            return {"is_regulator_judgement": True, "stance": "accepted", "measurement": "easi", "trial": None,
                    "point": "The CHMP agreed to percent change in EASI at Week 16 as an endpoint.",
                    "quote": "Evaluation of the mean percent change from baseline in EASI score at Week 16 is "
                             "therefore agreed by the CHMP."}
        # A made-up quote: must be dropped.
        return {"is_regulator_judgement": True, "stance": "concern", "measurement": "nonsense",
                "point": "x", "quote": "The CHMP found the endpoint entirely invalid and rejected it outright."}

    monkeypatch.setattr(llm, "call_tool", fake)
    monkeypatch.setenv("DESIGNER_LLM_API_KEY", "test")
    reader = comments.CommentReader(model_cache, model="claude-sonnet-5-5")
    doc = comments.RegulatorDoc(model_cache.entry("ema_report", RINVOQ.stem, "pdf"), "EMA", "variation_report",
                                "Rinvoq EMA assessment report X/0006", "")
    found = reader.read(doc, {"easi": ["EASI"]}, {"NCT03569293": ["Measure Up 1"]})
    assert [c.measurement_id for c in found] == ["easi"] and found[0].method == "llm_extract"
    assert reader.stats.dropped_quote == reader.stats.candidates - 1
    n = len(calls)
    # Again, offline: every answer comes from the cache, no calls.
    again = comments.CommentReader(model_cache, model="claude-sonnet-5-5", offline=True)
    assert len(again.read(doc, {"easi": ["EASI"]}, {"NCT03569293": ["Measure Up 1"]})) == 1
    assert len(calls) == n and again.stats.skipped_offline == 0


def test_offline_without_cached_answers_skips(model_cache, monkeypatch):
    monkeypatch.setattr(llm, "call_tool", lambda *a, **k: pytest.fail("no calls offline"))
    monkeypatch.setenv("DESIGNER_LLM_API_KEY", "test")
    reader = comments.CommentReader(model_cache, model="claude-sonnet-5-5", offline=True)
    doc = comments.RegulatorDoc(model_cache.entry("ema_report", RINVOQ.stem, "pdf"), "EMA", "variation_report", "R", "")
    assert reader.read(doc, {}, {}) == [] and reader.stats.skipped_offline == reader.stats.candidates > 0


def test_no_model_configured_means_rules(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    for k in list(__import__("os").environ):
        if k.startswith("DESIGNER_LLM_") or k == "ANTHROPIC_API_KEY":
            monkeypatch.delenv(k)
    assert comments.CommentReader(Cache(tmp_path)).extract.is_rules


def test_regulator_docs_include_laptop_fda_reviews(tmp_path):
    import json

    root = tmp_path / "cache"
    (root / "fda" / "BLA761055").mkdir(parents=True)
    (root / "fda" / "BLA761055" / "761055Orig1s000MedR.pdf").write_bytes(b"%PDF-1.4")
    (root / "fda" / "manifest.json").write_text(json.dumps({"BLA761055/761055Orig1s000MedR.pdf": {
        "url": "https://www.accessdata.fda.gov/x.pdf", "brand": "DUPIXENT", "indication": "atopic_dermatitis",
        "application": "BLA761055", "submission": "ORIG1", "doc_type": "Review", "kind": "document"}}))
    docs = comments.regulator_docs(Cache(root), get_scope("dupixent").products[0], get_scope("dupixent"))
    fda = [d for d in docs if d.agency == "FDA"]
    assert len(fda) == 1 and fda[0].kind == "review" and fda[0].decision_id


def test_ema_pdf_retries_a_rate_limit_page(monkeypatch):
    from types import SimpleNamespace

    import pytest

    from endpoint_designer.http import FetchError
    from endpoint_designer.sources import fetch

    monkeypatch.setattr(fetch.time, "sleep", lambda _s: None)
    replies = iter([b"<html>Sorry</html>", b"%PDF-1.7 ok"])
    http = SimpleNamespace(get=lambda url: SimpleNamespace(content=next(replies), url=url))
    assert fetch.ema_pdf(http, "https://ema/x.pdf", log=lambda _m: None).content.startswith(b"%PDF")
    always_page = SimpleNamespace(get=lambda url: SimpleNamespace(content=b"<html>", url=url))
    with pytest.raises(FetchError):
        fetch.ema_pdf(always_page, "https://ema/x.pdf", log=lambda _m: None, tries=2)


ENV_EXAMPLE = Path(__file__).parents[1] / ".env.example"


def _apple_block(tmp_path, monkeypatch):
    """.env.example with block A's macOS 27 lines (`fm serve`) uncommented, as .env."""
    for k in list(__import__("os").environ):
        if k.startswith("DESIGNER_LLM_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-in-the-shell")  # must not opt extraction in
    lines = ENV_EXAMPLE.read_text().splitlines()
    first = [i for i, ln in enumerate(lines) if ln.startswith("# DESIGNER_LLM_") and "TRIAGE" in ln][:2]
    on = [ln[2:] if i in first else ln for i, ln in enumerate(lines)]
    (tmp_path / ".env").write_text("\n".join(on))
    monkeypatch.chdir(tmp_path)


def test_env_example_apple_block_sets_triage_only(tmp_path, monkeypatch):
    _apple_block(tmp_path, monkeypatch)
    reader = comments.CommentReader(Cache(tmp_path))
    assert reader.extract.is_rules
    t = reader.triage
    assert (t.model, t.provider, t.base_url) == ("system", "openai", "http://127.0.0.1:1976/v1")


def test_triage_alone_filters_the_rules_baseline(model_cache, tmp_path, monkeypatch):
    doc = comments.RegulatorDoc(model_cache.entry("ema_report", RINVOQ.stem, "pdf"), "EMA", "variation_report",
                                "Rinvoq EMA assessment report X/0006", "")
    args = ({"easi": ["EASI"]}, {"NCT03569293": ["Measure Up 1"]})
    monkeypatch.setattr(llm, "call_tool", lambda *a, **k: pytest.fail("no model without settings"))
    monkeypatch.chdir(tmp_path)
    for k in list(__import__("os").environ):
        if k.startswith("DESIGNER_LLM_"):
            monkeypatch.delenv(k)
    rules = comments.CommentReader(model_cache).read(doc, *args)
    assert rules

    _apple_block(tmp_path, monkeypatch)
    asked = []

    def triage(cfg, *, prompt, tool, **kw):
        assert cfg.model == "system" and tool["name"] == "triage_passage" and len(prompt) < 3000
        asked.append(prompt)
        return {"relevant": "agreed by the CHMP" in prompt}

    monkeypatch.setattr(llm, "call_tool", triage)
    reader = comments.CommentReader(model_cache)
    kept = reader.read(doc, *args)
    assert len(asked) == reader.stats.candidates
    assert [c.quote for c in kept] == [c.quote for c in rules if "agreed by the CHMP" in c.quote]
    assert reader.stats.triaged_out == sum("agreed by the CHMP" not in p for p in asked)


def test_models_check(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from endpoint_designer.cli import app

    _apple_block(tmp_path, monkeypatch)
    monkeypatch.setattr(llm, "call_tool", lambda cfg, *, prompt, **k: {"relevant": "agreed by the CHMP" in prompt})
    out = CliRunner().invoke(app, ["models", "--check"])
    assert out.exit_code == 0, out.output
    assert "system via openai at 127.0.0.1:1976" in out.output and out.output.count("right") == 2
    monkeypatch.setattr(llm, "call_tool", lambda *a, **k: (_ for _ in ()).throw(llm.LLMError("could not reach")))
    out = CliRunner().invoke(app, ["models", "--check"])
    assert out.exit_code == 1 and "could not reach" in out.output


def test_triage_answer_names_the_speaker_first():
    assert comments.triage_answer({"who_judges": "regulator", "relevant": True}) is True
    assert comments.triage_answer({"who_judges": "nobody", "relevant": True}) is False  # a study description
    assert comments.triage_answer({"relevant": "false"}) is False
    assert comments.triage_answer(None) is None
