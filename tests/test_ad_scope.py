"""Atopic dermatitis across all seven products (milestone M3), built offline
from recorded payloads."""
import pytest

from endpoint_designer import query
from endpoint_designer.parse import label as label_parse

AD = ("atopic dermatitis",)


@pytest.fixture(scope="module")
def con(ad_db):
    c = query.connect(ad_db)
    yield c
    c.close()


def _cited(label):
    parsed = label_parse.parse_label(label)
    secs = {s.number for s in parsed.sections_for(AD)}
    return {c.acronym: c.nct_id for c in parsed.citations if c.section in secs}


# ------------------------------------------------------------------ labels


def test_a_one_indication_label_without_subsections_still_has_its_trials(labels):
    assert _cited(labels("adbry")) == {"ECZTRA 1": "NCT03131648", "ECZTRA 2": "NCT03160885",
                               "ECZTRA 3": "NCT03363854", "ECZTRA 6": "NCT03526861"}


def test_parallel_citation_lists_pair_names_with_ids(labels):
    # "(AD-1, AD-2, AD-3; NCT03569293, NCT03607422, and NCT03568318, respectively)"
    assert _cited(labels("rinvoq")) == {"AD-1": "NCT03569293", "AD-2": "NCT03607422", "AD-3": "NCT03568318"}
    # "ADvocate 1, ADvocate 2 and ADhere (NCT04146363, NCT04178967, NCT04250337)"
    assert _cited(labels("ebglyss")) == {"ADvocate 1": "NCT04146363", "ADvocate 2": "NCT04178967",
                                 "ADhere": "NCT04250337"}


def test_tables_without_thead_get_their_header_rows_and_lose_their_tfoot(labels):
    parsed = label_parse.parse_label(labels("cibinqo"))
    table = next(t for t in parsed.tables if t.number == 9)
    values = label_parse.table_values(table, "14")
    assert table.header_rows == 3
    assert not any(v.row_label.startswith("Abbreviations") for v in values)
    iga = {v.column_path: v.value_text for v in values if v.row_label == "IGA 0 or 1" and v.statistic is None}
    assert iga[("Trial-AD-1", "CIBINQO", "200 mg QD N=154")] == "44%"


def test_footnote_marks_and_difference_rows(labels):
    parsed = label_parse.parse_label(labels("rinvoq"))
    table = next(t for t in parsed.tables if t.number == 21)
    values = label_parse.table_values(table, "14.3")
    rows = {v.row_label for v in values}
    assert "EASI-75" in rows and "EASI-75a" not in rows  # <sup>a</sup> dropped
    diffs = [v for v in values if v.statistic == "difference"]
    assert diffs and all(not v.row_label.lower().startswith("difference") for v in diffs)


# ------------------------------------------------------------------- graph


def test_every_product_and_its_standing(con):
    rows = con.execute("""
        SELECT p.name, a.agency, d.submission, d.action_date
        FROM graph.product p JOIN graph.application a USING (product_id) JOIN graph.decision d USING (application_id)
        """).fetchall()
    names = {r[0] for r in rows}
    assert names == {"Dupixent", "Adtralza", "Ebglyss", "Nemluvio", "Rinvoq", "Cibinqo", "Olumiant"}
    # Nemluvio's AD approval is its own BLA, not the prurigo nodularis one.
    assert ("Nemluvio", "FDA", "ORIG 1", "2024-12-13") in rows
    # Baricitinib: authorised in the EU for AD, never approved for it in the US.
    assert {r[1] for r in rows if r[0] == "Olumiant"} == {"EMA"}


def test_an_eu_only_product_still_has_its_trials(con):
    trials = {r[0] for r in con.execute("""
        SELECT t.acronym FROM graph.edge e JOIN graph.product p ON p.product_id = e.src_id
        JOIN graph.trial t ON t.trial_id = e.dst_id
        WHERE e.rel = 'TESTED_IN' AND p.name = 'Olumiant'""").fetchall()}
    assert trials == {"BREEZE-AD1", "BREEZE-AD2", "BREEZE-AD7"}


def test_every_label_value_agrees_or_is_flagged(con):
    rows = [r for r in query.crosscheck(con) if r["source"] == "fda_label"]  # SmPC: tests/test_smpc.py
    assert len(rows) >= 100
    # A registry that posts counts is compared as a percentage of its n:
    # ECZTRA 1 placebo, 14 of 197 = 7.1%, against the label's 7%.
    ecztra1 = [r for r in rows if r["acronym"] == "ECZTRA 1" and r["row_label"] == "IGA 0 or 1"]
    assert ecztra1 and all(r["agrees"] for r in ecztra1)
    assert any("14/197" in r["registry_value"] for r in ecztra1)
    # What differs is a different analysis population, and is flagged, not dropped:
    # ECZTRA 2's label n is 577 of 591 randomised; ARCADIA's PP-NRS row counts
    # only subjects with a baseline score >= 4.
    flagged = {r["acronym"] for r in rows if not r["agrees"]}
    assert flagged <= {"ECZTRA 2", "ECZTRA 3", "ARCADIA 1", "ARCADIA 2"}


def test_adolescent_tables_land_on_adolescent_outcomes(con):
    rows = con.execute("""
        SELECT te.registered_text FROM graph.result r JOIN graph.trial_endpoint te USING (trial_endpoint_id)
        WHERE r.source = 'fda_label' AND r.trial_id IN ('NCT03569293', 'NCT03607422') AND r.passage_id IN (
            SELECT passage_id FROM graph.passage WHERE locator LIKE 'Table 23 %')""").fetchall()
    assert rows and all(t.startswith("Adolescents:") for (t,) in rows)


def test_main_population_outcome_beats_a_subpopulation(con):
    rows = con.execute("""
        SELECT DISTINCT te.registered_text FROM graph.result r JOIN graph.trial_endpoint te USING (trial_endpoint_id)
        WHERE r.source = 'fda_label' AND r.trial_id = 'NCT03989349'""").fetchall()
    assert rows and not any("Severe Pruritus Population" in t for (t,) in rows)


def test_precedent_for_iga_spans_every_product(con):
    p = query.precedent(con, "IGA", levels=("primary",))
    assert set(p.measurements) == {"physicians_global_assessment_skin", "viga_ad"}
    by_product = {r.product for r in p.rows}
    assert by_product == {"Dupixent", "Adtralza", "Ebglyss", "Nemluvio", "Rinvoq", "Cibinqo", "Olumiant",
                          "Rocatinlimab", "Amlitelimab"}  # the last two in development
    olumiant = next(r for r in p.rows if r.product == "Olumiant")
    assert olumiant.fda is None and olumiant.ema
    assert all(r.form_id == "responder_proportion" for r in p.rows if r.measurement_id == "viga_ad")


