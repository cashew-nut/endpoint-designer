"""Oncology, NSCLC pilot (docs/ONCOLOGY.md): the scope, the label sections it
reads, the narrower indications its FDA actions approved, and the new FDA
pages it fetches. Recorded payloads, offline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from endpoint_designer import query
from endpoint_designer.cache import Cache
from endpoint_designer.parse import oncology as onc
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


def test_new_tables_are_filled_by_oncology_only(both_db):
    import duckdb

    c = duckdb.connect(str(both_db), read_only=True)
    for t in ("population", "analysis", "effect"):
        outside = c.execute(f"""
            SELECT count(*) FROM graph.{t} x WHERE x.trial_id NOT IN (
                SELECT e.src_id FROM graph.edge e JOIN graph.indication i ON i.indication_id = e.dst_id
                WHERE e.rel = 'STUDIES' AND i.ncit_code IS NOT NULL)""").fetchone()[0]
        assert outside == 0, t
        assert c.execute(f"SELECT count(*) FROM graph.{t}").fetchone()[0] > 0, t
    assert c.execute("SELECT count(*) FROM graph.obligation").fetchone()[0] == 0  # O4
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


# ── O1: statistic blocks, populations, data cuts, effects ────────────────



def _table(labels, brand: str, caption_word: str):
    parsed = parse_label(labels(brand))
    return next(t for t in parsed.tables if caption_word in (t.caption or "").upper())


@pytest.mark.parametrize("text, want", [
    ("10.3 (6.7, NR)", (10.3, 6.7, None, "ci", False)),
    ("NR (1.9+, 14.5+)", (None, 1.9, 14.5, "range", True)),
    ("0.63(0.45, 0.87)", (0.63, 0.45, 0.87, "ci", False)),
    ("45% (37, 53)", (45.0, 37.0, 53.0, "ci", False)),
])
def test_label_cells_parse_into_estimate_and_bounds(text, want):
    p = onc.parse_cell(text)
    assert (p.value, p.lower, p.upper, p.bounds, p.censored) == want


def test_events_cell_is_a_count_and_percentage():
    p = onc.parse_cell("73 (47%)")
    assert (p.count, p.value, p.unit) == (73, 47.0, "%")


def test_keynote_024_table_reads_as_statistic_blocks(labels):
    vals = onc.table_values(_table(labels, "keytruda", "KEYNOTE-024"))
    hr = [v for v in vals if v.kind == "hazard_ratio" and v.endpoint == "Progression-free survival"]
    assert len(hr) == 1 and hr[0].arm is None and len(hr[0].arms) == 2
    assert (hr[0].parsed.value, hr[0].parsed.lower, hr[0].parsed.upper) == (0.50, 0.37, 0.68)
    medians = [v for v in vals if v.kind == "median" and v.endpoint == "Overall survival"]
    assert {v.parsed.text for v in medians} == {"30.0 (18.3, NR)", "14.2 (9.8, 19.0)"}
    assert all(onc.analysis_of(v.footnotes).kind == "final" for v in medians)
    os_hr = next(v for v in vals if v.kind == "hazard_ratio" and v.endpoint == "Overall survival")
    assert onc.analysis_of(os_hr.footnotes).kind == "interim"
    dor = [v for v in vals if v.endpoint == "Duration of response"]
    assert dor and all(v.kind == "median" for v in dor)


def test_a_spanning_endpoint_heading_is_not_a_header_row(labels):
    # CHECKMATE-816: "Event-free Survival (EFS) per BICR" spans the table
    # under the arm headers; the HR is repeated under both arms.
    vals = onc.table_values(_table(labels, "opdivo", "CHECKMATE-816"))
    arms = {v.arm for v in vals if v.arm}
    assert arms == {"OPDIVO and Platinum-Doublet Chemotherapy", "Platinum-Doublet Chemotherapy"}
    efs_hr = [v for v in vals if v.kind == "hazard_ratio" and v.endpoint == "Event-free survival"]
    assert len(efs_hr) == 1 and efs_hr[0].assessor == "bicr"


def test_a_table_marked_all_header_keeps_its_arms(labels):
    vals = onc.table_values(_table(labels, "imfinzi", "PACIFIC"))
    assert {v.arm for v in vals if v.arm} == {"IMFINZI", "Placebo"}
    assert {v.endpoint for v in vals} == {"Overall survival", "Progression-free survival"}


@pytest.mark.parametrize("text, label, itt", [
    (None, "all randomised", True),
    ("The ITT population included all randomized participants.", "all randomised", True),
    ("TPS ≥50%", "PD-L1 TPS >=50%", False),
    ("Participants with PD-L1 TPS ≥ 1%", "PD-L1 TPS >=1%", False),
    ("All confirmed responders (participants demonstrating CR or PR)", "responders", False),
])
def test_populations_are_canonical(text, label, itt):
    got, _, is_itt = onc.population_of(text)
    assert (got, is_itt) == (label, itt)


def test_registry_text_names_its_data_cutoff():
    a = onc.analysis_of(("12 months", "The data cutoff was 10-July-2017. The median OS rate is presented."))
    assert a.data_cutoff == "10-July-2017"


def test_keynote_024_trial_view_has_hazard_ratios_beside_the_registry(con):
    v = query.trial(con, "KEYNOTE-024")
    by_text = {ep.registered_text: ep for ep in v.trial.endpoints}
    pfs = by_text["Progression Free Survival (PFS) Rate at Month 6"]
    hrs = {(x.source, x.value, x.lower, x.upper, x.analysis) for x in pfs.effects if x.measure == "hazard_ratio"}
    assert ("fda_label", "0.50 (0.37, 0.68)", 0.37, 0.68, "interim") in hrs
    assert any(s == "ctgov" and lo == 0.37 and hi == 0.68 for s, _, lo, hi, _ in hrs)
    assert all(x.population == "all randomised" and x.passage_id for x in pfs.effects)
    os_ = by_text["Overall Survival (OS) Rate"]
    finals = [x for x in os_.values if x.statistic == "median" and x.analysis == "final"]
    assert {x.value for x in finals} == {"30.0 (18.3, NR)", "14.2 (9.8, 19.0)"}
    assert {x.source for x in os_.effects if x.measure == "hazard_ratio"} >= {"ctgov", "fda_label"}
    assert {x.experimental for x in os_.effects} == {"Pembrolizumab"}


def test_keynote_042_effects_carry_the_biomarker_population(con):
    v = query.trial(con, "KEYNOTE-042")
    pops = {x.population for ep in v.trial.endpoints for x in ep.effects if x.source == "fda_label"}
    assert {"PD-L1 TPS >=50%", "PD-L1 TPS >=1%"} <= pops


def test_immunology_values_say_nothing_new(con):
    v = query.trial(con, "SOLO 1")
    assert all(x.statistic is None and x.population is None for ep in v.trial.endpoints for x in ep.values)
    assert all(not ep.effects for ep in v.trial.endpoints)


def test_mcp_trial_lines_carry_comparisons(con):
    from endpoint_designer import mcp_server

    out = mcp_server._trial(query.trial(con, "KEYNOTE-024").trial)
    lines = [x for ep in out["endpoints"] for x in ep.get("comparisons", [])]
    assert any("hazard ratio 0.50 (0.37, 0.68)" in x and "interim" in x and "fda_label" in x for x in lines)


# ── O2: the knowledge base's oncology qualifiers ─────────────────────────


def test_keynote_024_primary_conforms_with_criteria_and_assessor(con):
    v = query.trial(con, "KEYNOTE-024")
    primary = next(ep for ep in v.trial.endpoints if ep.level == "primary")
    c = primary.conformed
    assert (c["named_endpoint_id"], c["measurement_id"], c["form_id"], c["direction_id"]) == (
        "pfs", "tumour_burden_recist", "time_to_event", "longer_is_better")
    assert (c["response_criteria"], c["assessor"]) == ("recist_1_1", "bicr")


def test_qualifiers_stay_out_of_immunology(both_db):
    import duckdb

    c = duckdb.connect(str(both_db), read_only=True)
    n = c.execute("""
        SELECT count(*) FROM graph.endpoint e JOIN graph.trial_endpoint te USING (endpoint_id)
        JOIN graph.edge s ON s.src_id = te.trial_id AND s.rel = 'STUDIES'
        JOIN graph.indication i ON i.indication_id = s.dst_id
        WHERE i.ncit_code IS NULL AND (e.response_criteria IS NOT NULL OR e.assessor IS NOT NULL)""").fetchone()[0]
    assert n == 0


# ── O3: all eight products, SmPC, abstracts, the registry check ─────────


@pytest.mark.parametrize("text, label", [
    ("PD-L1 < 1%", "PD-L1 <1%"),
    ("PD-L1 ≥ 1% to 49%", "PD-L1 >=1% and PD-L1 <=49%"),
    ("patients with a PD-L1 TPS of 50% or greater", "PD-L1 TPS >=50%"),
    ("TPS of at least 1%", "PD-L1 TPS >=1%"),
])
def test_worded_and_ranged_pd_l1_cuts(text, label):
    assert onc.population_of(text)[0] == label


def test_abstract_hazard_ratio_on_the_endpoint_named_before_it():
    s = ("Median progression-free survival was 10.3 months (95% CI, 6.7 to not reached) in the pembrolizumab group "
         "versus 6.0 months (95% CI, 4.2 to 6.2) in the chemotherapy group (hazard ratio for disease progression "
         "or death, 0.50; 95% CI, 0.37 to 0.68; P<0.001).")
    (e,) = onc.abstract_effects(s)
    assert (e.endpoint, e.value_text, e.p_value, e.population) == (
        "Progression-free survival", "0.50 (0.37, 0.68)", "<0.001", None)
    (sub,) = onc.abstract_effects("Among patients with brain metastases, the hazard ratio for PFS was 0.32 "
                                  "(95% CI, 0.15 to 0.69).")
    assert sub.population == "brain metastases"


def test_a_subgroup_copy_of_an_endpoint_does_not_take_the_whole_trial_value(con):
    # CheckMate 057 registers ORR and "ORR by PD-L1 Expression at Baseline";
    # the label's overall ORR goes on the first.
    v = query.trial(con, "CheckMate057")
    by_text = {ep.registered_text: ep for ep in v.trial.endpoints}
    assert any(x.source == "fda_label" for x in by_text["Objective Response Rate (ORR)"].values)
    assert not any(x.source == "fda_label"
                   for x in by_text["Objective Response Rate (ORR) by PD-L1 Expression at Baseline"].values)


def test_smpc_oncology_tables_read_as_statistic_blocks(con):
    v = query.trial(con, "KEYNOTE-024")
    smpc = [x for ep in v.trial.endpoints for x in ep.values if x.source == "ema_smpc"]
    assert any(x.statistic == "median" for x in smpc) or any(
        x.source == "ema_smpc" for ep in v.trial.endpoints for x in ep.effects)


def test_registry_check_gives_every_oncology_difference_a_reason(con):
    rows = [r for r in query.crosscheck(con) if r["estimate"] is not None]
    effects = query.crosscheck_effects(con)
    assert rows and effects
    assert all(r["agrees"] or r["reason"] for r in rows + effects)
    hr = {(r["acronym"], r["row_label"].split(" | ")[0], r["source"]): r for r in effects}
    assert hr[("KEYNOTE-024", "PFS", "fda_label")]["agrees"]
    os_ = hr[("KEYNOTE-024", "OS", "fda_label")]
    assert not os_["agrees"] and os_["reason"].startswith("different data cuts: label interim")


def test_abstract_hazard_ratios_are_placed_and_checked(con):
    effects = [r for r in query.crosscheck_effects(con) if r["source"] == "publication"]
    assert any(r["acronym"] == "KEYNOTE-024" and r["agrees"] and r["label_value"] == "0.50 (0.37, 0.68)"
               for r in effects)


def test_immunology_check_is_unchanged(con):
    rows = [r for r in query.crosscheck(con) if r["estimate"] is None and r["source"] == "fda_label"]
    assert rows and all(r["reason"] is None for r in rows)
