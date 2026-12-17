"""M7: per-arm results from PubMed abstracts, graded `publication`, for
approved products and for products still in development. The rules baseline
is checked on recorded abstracts, and the build's placements against
ClinicalTrials.gov."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from endpoint_designer import query
from endpoint_designer.mcp_server import create_server
from endpoint_designer.parse import abstract as A

PUBMED = Path(__file__).parent / "fixtures" / "cache" / "pubmed"


def _abstract(pmid: str) -> A.Abstract:
    for f in sorted(PUBMED.glob("efetch_*.xml")):
        for ab in A.parse_efetch(f.read_bytes()):
            if ab.pmid == pmid:
                return ab
    raise LookupError(pmid)


def _read(pmid, names, terms):
    return [(v.trial, v.arm, v.value, v.count, v.n, v.population)
            for v in A.read_values(_abstract(pmid), names, terms)]


@pytest.fixture(scope="module")
def con(both_db):
    c = query.connect(both_db)
    yield c
    c.close()


# ---- the rules baseline ---------------------------------------------------

def test_rocatinlimab_lancet_two_trials_in_one_sentence():
    rows = _read("41314226", {"ROCKET-IGNITE": "NCT05398445", "ROCKET-HORIZON": "NCT05651711"},
                 ("rocatinlimab", "AMG 451", "KHK4083"))
    easi75 = [r for r in rows if r[3] in (138, 78, 28, 178, 25)]
    assert easi75 == [
        ("NCT05398445", "300 mg rocatinlimab", "42", 138, 326, None),
        ("NCT05398445", "150 mg rocatinlimab", "36", 78, 215, None),
        ("NCT05398445", "placebo", "13", 28, 219, None),
        ("NCT05651711", "rocatinlimab", "33", 178, 543, None),
        ("NCT05651711", "placebo", "14", 25, 183, None),
    ]
    # "percentage difference vs placebo: 300 mg rocatinlimab 29·5% [95% CI ...]" is a statistic, not an arm.
    assert not any(r[2] in ("29.5", "23.4", "19.1") for r in rows)


def test_amlitelimab_respectively_lists_and_the_treatment_policy_estimand():
    rows = _read("43112881", {"COAST-1": "NCT06130566", "COAST-2": "NCT06181435"}, ("amlitelimab",))
    assert ("NCT06130566", "4-weekly amlitelimab", "21", 63, None, None) in rows
    assert ("NCT06130566", "12-weekly amlitelimab", "23", 34, None, None) in rows
    # "In the treatment policy analysis, ...": a second analysis of the same endpoints, kept apart.
    assert ("NCT06181435", "4-weekly amlitelimab", "50", 145, None, "treatment policy estimand") in rows


def test_tozorakimab_populations_and_respectively_without_a_list():
    rows = _read("42708515", {"OBERON": "NCT05166889", "TITANIA": "NCT05158387"}, ("tozorakimab", "MEDI3506"))
    assert ("NCT05166889", "tozorakimab", "1.34", None, None, "former smokers") in rows
    assert ("NCT05158387", "placebo", "2.07", None, None, "former smokers") in rows
    # "In the overall population, ... 1.44 events and 2.03 events, respectively, in TITANIA".
    assert ("NCT05158387", "tozorakimab", "1.44", None, None, None) in rows
    assert ("NCT05158387", "placebo", "2.03", None, None, None) in rows


def test_a_number_names_the_trial_that_follows_it():
    """"... (46 [16%] of 281 patients) in Measure Up 1 (...) and Measure Up 2 (166 [60%] ...": each
    trial's numbers, not the first trial's name for both."""
    rows = _read("34023008", {"Measure Up 1": "NCT03569293", "MEASURE UP 2": "NCT03607422"},
                 ("upadacitinib",))
    by_trial = {(r[0], r[1], r[3]) for r in rows}
    assert ("NCT03569293", "upadacitinib 15 mg", 196) in by_trial
    assert ("NCT03607422", "upadacitinib 15 mg", 166) in by_trial
    assert ("NCT03569293", "placebo", 46) in by_trial


def test_versus_pairs_and_an_unattributable_tail():
    """"tralokinumab vs. placebo achieved IGA 0/1: 15·8% vs. 7·1% in ECZTRA 1 [...] and 22·2% vs.
    10·9% in ECZTRA 2 (...) and EASI 75: 25·0% vs. 12·7% (...) and 33·2% vs. 11·4%": the EASI 75
    pairs could be either trial's, so they are left out."""
    rows = _read("33000465", {"ECZTRA 1": "NCT03131648", "ECZTRA 2": "NCT03160885"}, ("tralokinumab",))
    assert ("NCT03131648", "tralokinumab", "15.8") in {r[:3] for r in rows}
    assert ("NCT03131648", "placebo", "7.1") in {r[:3] for r in rows}
    assert ("NCT03160885", "tralokinumab", "22.2") in {r[:3] for r in rows}
    assert not any(r[2] in ("25.0", "33.2") and r[0] for r in rows)


def test_count_before_the_bracket_and_relative_reductions():
    rows = _read(_solo_pmid(), {"SOLO 1": "NCT02277743", "SOLO 2": "NCT02277769"},
                 ("dupilumab",))
    assert ("NCT02277743", "dupilumab every other week", "38", 85, None, None) in rows
    assert A._is_statistic("reduced exacerbation rates vs placebo by 29 % (RR 0.71)",
                           next(A._VALUE_RE.finditer("reduced exacerbation rates vs placebo by 29 % (RR 0.71)")))


def _solo_pmid() -> str:
    for f in sorted(PUBMED.glob("efetch_*.xml")):
        for ab in A.parse_efetch(f.read_bytes()):
            if "SOLO 1 and SOLO 2" in ab.title or ("SOLO 1" in ab.text and "85 patients (38%)" in ab.text):
                return ab.pmid
    raise LookupError("SOLO abstract")


def test_reviews_and_post_hoc_papers_are_not_read_for_numbers():
    assert not A.Abstract("1", "A post hoc analysis of SOLO 1", None, None, ["Randomized Controlled Trial"],
                          [], []).reports_a_trial
    assert not A.Abstract("1", "Dupilumab: a review", None, None, ["Review"], [], []).reports_a_trial
    assert A.Abstract("1", "Tozorakimab to Prevent COPD Exacerbations.", None, None,
                      ["Randomized Controlled Trial"], [], []).reports_a_trial


# ---- the build ------------------------------------------------------------

def _pub(con, trial_id):
    return query._rows(con, """
        SELECT a.title AS arm, r.value_text, r.link_method, te.level, te.registered_text
        FROM graph.result r JOIN graph.arm a USING (arm_id)
        LEFT JOIN graph.trial_endpoint te USING (trial_endpoint_id)
        WHERE r.source = 'publication' AND r.trial_id = ? ORDER BY te.level, a.title""", (trial_id,))


def test_publication_values_sit_on_the_endpoint_they_report(con):
    rocket = _pub(con, "NCT05398445")
    viga = [r for r in rocket if r["value_text"].startswith("24%")][0]
    # vIGA-AD 0/1 with the ≥2-point reduction (77 of 326), not the primary revised IGA (74 of 326).
    assert viga["level"] == "secondary" and "2-Point Reduction" in viga["registered_text"]
    oberon = {(r["arm"], r["value_text"]): r for r in _pub(con, "NCT05166889")}
    assert oberon[("tozorakimab [former smokers]", "1.34")]["level"] == "primary"
    assert "former or current smokers" in oberon[("tozorakimab", "1.41")]["registered_text"]
    solo = _pub(con, "NCT02277743")
    assert {r["link_method"] for r in solo} == {"named primary endpoint"}  # "the primary outcome occurred in ..."


def test_publication_values_agree_with_the_registry(con):
    # Immunology only: oncology abstracts report other data cuts and landmark
    # times than the registry, which O3 of docs/ONCOLOGY.md handles.
    nsclc = {t for (t,) in con.execute("SELECT src_id FROM graph.edge WHERE rel = 'STUDIES' AND dst_id = 'nsclc'")
             .fetchall()}
    rows = [r for r in query.crosscheck(con) if r["source"] == "publication" and r["trial_id"] not in nsclc]
    assert len(rows) >= 20
    assert all(r["agrees"] for r in rows), [r for r in rows if not r["agrees"]]


def test_a_product_in_development_shows_where_it_stands(con):
    o = query.overview(con)
    products = {p["product"]: p for i in o["indications"] for p in i["products"]}
    assert products["Rocatinlimab"]["fda"] is None and products["Rocatinlimab"]["development"].startswith("phase 3")
    assert "development" not in products["Dupixent"]
    v = query.trial(con, "OBERON")
    assert v.trial.publications[0]["pmid"] == "42708515" and v.trial.publications[0]["reports_results"]


def test_mcp_check_counts_publication_values(both_db):
    from mcp import Client

    async def go():
        async with Client(create_server(both_db)) as c:
            return await c.call_tool("check_label_against_registry", {"trial": "ROCKET-IGNITE"})

    import asyncio
    r = asyncio.run(go())
    summary = json.loads(r.content[0].text)["summary"]
    assert summary["publication"]["placed"] >= 6 and summary["publication"]["agree"] == summary["publication"]["placed"]
