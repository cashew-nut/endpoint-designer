"""Oncology, NSCLC pilot (docs/ONCOLOGY.md): the scope, the label sections it
reads, the narrower indications its FDA actions approved, and the new FDA
pages it fetches. Recorded payloads, offline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from endpoint_designer import query
from endpoint_designer.cache import Cache
from endpoint_designer.parse.label import _clean_acronym, parse_label
from endpoint_designer.scope import get_scope
from endpoint_designer.sources.fetch import FDA_ONCOLOGY_PAGES, fetch_scope

FIXTURE_CACHE = Path(__file__).parent / "fixtures" / "cache"


@pytest.fixture(scope="module")
def con(both_db):
    c = query.connect(both_db)
    yield c
    c.close()


def _sections(labels, brand: str) -> list[str]:
    return [s.number for s in get_scope("nsclc").label_sections(parse_label(labels(brand)))]


def test_oncology_headings_name_the_tumour_after_the_setting(labels):
    # "Adjuvant Treatment of Early-Stage EGFR Mutation-Positive Non-Small Cell Lung Cancer"
    assert _sections(labels, "tagrisso") == ["14.1", "14.2", "14.3", "14.4", "14.5"]
    # Neoadjuvant and perioperative NSCLC, then metastatic; melanoma (14.1, 14.2) left out.
    assert _sections(labels, "opdivo") == ["14.3", "14.4", "14.5"]
    assert _sections(labels, "lumakras") == ["14.1"]  # not 14.2, colorectal cancer
    assert _sections(labels, "imfinzi") == ["14.1"]  # not 14.2, small cell lung cancer


def test_immunology_headings_keep_the_short_window(labels):
    assert [s.number for s in get_scope("atopic_dermatitis").label_sections(parse_label(labels("dupixent")))] == [
        "14.1"]


def test_a_trial_code_after_other_words_is_the_trial_name():
    assert _clean_acronym("Non-Squamous NSCLC CHECKMATE-057") == "CHECKMATE-057"
    assert _clean_acronym("Platinum-Doublet Chemotherapy CHECKMATE-9LA") == "CHECKMATE-9LA"
    assert _clean_acronym("SOLO 1") == "SOLO 1"
    assert _clean_acronym("Trial AD-1526") == "AD-1526"
    assert _clean_acronym("Liberty-AD-HAFT") == "Liberty-AD-HAFT"


def test_keytruda_label_is_the_intravenous_one(labels):
    # A brand search for KEYTRUDA finds KEYTRUDA QLEX (BLA761467); the scope
    # looks the label up by application number.
    assert labels("keytruda")["openfda"]["application_number"] == ["BLA125514"]


def test_label_trials_for_nsclc(con):
    trials = {a: t for t, a in con.execute("""
        SELECT t.trial_id, t.acronym FROM graph.trial t
        JOIN graph.edge e ON e.rel = 'STUDIES' AND e.src_id = t.trial_id AND e.dst_id = 'nsclc'""").fetchall()}
    for name in ("KEYNOTE-024", "KEYNOTE-189", "FLAURA", "ADAURA", "PACIFIC", "CheckMate 816", "PAPILLON",
                 "MARIPOSA", "CodeBreaK 100", "CodeBreaK 200", "KRYSTAL-1", "KRYSTAL-12", "EXCLAIM-2"):
        assert name in trials, name
    assert len(trials) == 31


def test_an_fda_action_narrows_the_indication(con):
    rows = query._rows(con, """
        SELECT d.submission, i.label, i.parent_id, i.setting, i.line, i.biomarker, i.combination, i.ncit_code
        FROM graph.decision d JOIN graph.application a USING (application_id)
        JOIN graph.edge e ON e.src_id = d.decision_id AND e.rel = 'FOR_NARROWER_INDICATION'
        JOIN graph.indication i ON i.indication_id = e.dst_id
        WHERE a.number = 'NDA208065'
        ORDER BY d.action_date""")
    flaura = next(r for r in rows if r["submission"] == "SUPPL 8")
    assert flaura["parent_id"] == "nsclc" and flaura["ncit_code"] == "C2926"
    assert (flaura["setting"], flaura["line"], flaura["biomarker"], flaura["combination"]) == (
        "metastatic", "first", "EGFR exon 19 deletion or L858R", "monotherapy")
    assert "adjuvant" in {r["setting"] for r in rows}
    # The approval still counts for the tumour type as a whole.
    assert con.execute("""
        SELECT count(*) FROM graph.edge WHERE rel = 'FOR_INDICATION' AND dst_id = 'nsclc'
          AND src_id IN (SELECT decision_id FROM graph.decision d JOIN graph.application a USING (application_id)
                         WHERE a.number = 'NDA208065')""").fetchone()[0] == 6


def test_an_approval_rests_on_its_trials(con):
    supported = {t for (t,) in con.execute("""
        SELECT e.dst_id FROM graph.edge e JOIN graph.decision d ON d.decision_id = e.src_id
        JOIN graph.application a USING (application_id)
        WHERE e.rel = 'SUPPORTED_BY' AND a.number = 'BLA125514'""").fetchall()}
    assert {"NCT02142738", "NCT02578680", "NCT02220894", "NCT03425643"} <= supported


def test_withdrawn_on_both_sides(con):
    # Exkivity: no US label left, an FDA action from Drugs@FDA, and an EU
    # application withdrawn before any opinion.
    p = query.precedent(con, "progression", indication="nsclc")
    assert p.rows
    ema = {k: a for _p, a, k, d in con.execute("""
        SELECT p.name, a.agency, d.kind, d.action_date FROM graph.product p
        JOIN graph.application a USING (product_id) JOIN graph.decision d USING (application_id)
        WHERE p.inn = 'mobocertinib'""").fetchall()}
    assert ema["application_withdrawn"] == "EMA" and ema["approval"] == "FDA"


def test_new_tables_exist_and_immunology_leaves_them_empty(both_db):
    import duckdb

    c = duckdb.connect(str(both_db), read_only=True)
    for t in ("population", "analysis", "effect", "obligation"):
        assert c.execute(f"SELECT count(*) FROM graph.{t}").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM graph.indication WHERE parent_id IS NULL").fetchone()[0] == 3


def test_fetch_reads_oncology_pages_and_labels_by_application(tmp_path, monkeypatch):
    seen: list[tuple[str, dict]] = []

    class Resp:
        def __init__(self, url, body):
            self.url, self.content = url, body

    class FakeHttp:
        def get(self, url, params=None):
            seen.append((url, params or {}))
            if "label.json" in url:
                return Resp(url, (FIXTURE_CACHE / "openfda_label" / "krazati.json").read_bytes())
            if "drugsfda.json" in url:
                return Resp(url, json.dumps({"results": [{"submissions": []}]}).encode())
            if "/studies/" in url:
                return Resp(url, b"{}")
            if "esearch" in url:
                return Resp(url, json.dumps({"esearchresult": {"idlist": []}}).encode())
            if url.endswith(".pdf"):
                return Resp(url, b"%PDF-1.4 fake")
            return Resp(url, b"<html></html>")

    import dataclasses

    sc = get_scope("nsclc")
    sc = dataclasses.replace(sc, products=tuple(p for p in sc.products if p.inn == "adagrasib"))
    fetch_scope(sc, Cache(tmp_path), http=FakeHttp())
    label_searches = [p["search"] for u, p in seen if "label.json" in u]
    assert label_searches == ['openfda.application_number:"NDA216340"']
    assert {u for u, _ in seen if "www.fda.gov" in u} == set(FDA_ONCOLOGY_PAGES.values())
