"""COPD, the second indication, in the same database as atopic dermatitis."""
from __future__ import annotations

from pathlib import Path

import duckdb

from endpoint_designer import query
from endpoint_designer.parse import label as label_parse
from endpoint_designer.parse import regulatory, smpc
from endpoint_designer.scope import ALL, get_scopes

FIXTURE_CACHE = Path(__file__).parent / "fixtures" / "cache"


def _con(db):
    return duckdb.connect(str(db), read_only=True)


def test_all_means_every_indication_once():
    assert [s.name for s in get_scopes("all")] == list(ALL) == ["atopic_dermatitis", "copd", "nsclc"]
    assert [s.name for s in get_scopes("copd, dupixent")] == ["copd", "dupixent"]


def test_exacerbation_rate_precedent_in_copd(both_db):
    p = query.precedent(_con(both_db), "exacerbation", levels=("primary",), indication="copd")
    standing = {r.product: (r.fda, r.ema) for r in p.rows}
    assert set(standing) == {"Dupixent", "Nucala", "Daxas", "Tozorakimab", "Itepekimab"}
    assert standing["Tozorakimab"] == (None, None)  # in development: no label, no authorisation
    assert next(r for r in p.rows if r.product == "Itepekimab").development.startswith("phase 3")
    assert standing["Dupixent"][0].startswith("efficacy_supplement 2024-09-27")
    assert standing["Nucala"][0].startswith("efficacy_supplement 2025-05-22")
    # The medicines report's indication text has no COPD for Nucala yet; its
    # SmPC section 4.1 does, so the EU standing comes from there.
    assert standing["Nucala"][1].startswith("marketing_authorisation")
    assert standing["Daxas"] == ("approval 2011-02-28", "marketing_authorisation 2010-07-05")
    assert {r.indication for r in p.rows} == {"Chronic obstructive pulmonary disease"}
    forms = {(r.acronym, r.form_id) for r in p.rows}
    assert ("METREO", "event_rate") in forms and ("BOREAS", "event_rate") in forms


def test_standing_is_per_indication(both_db):
    con = _con(both_db)
    ad = query.precedent(con, "IGA", levels=("primary",), indication="atopic")
    dupixent_ad = next(r for r in ad.rows if r.product == "Dupixent")
    assert dupixent_ad.fda.startswith("approval 2017-03-28")  # not the 2024 COPD supplement
    assert query.precedent(con, "IGA", indication="copd").rows == []


def test_a_withdrawn_eu_application(both_db):
    p = query.precedent(_con(both_db), "fev1", levels=("primary",), indication="copd")
    ohtuvayre = next(r for r in p.rows if r.product == "Ohtuvayre")
    assert ohtuvayre.fda == "approval 2024-06-26"
    assert ohtuvayre.ema == "application_withdrawn 2025-10-30"


def test_withdrawal_date_from_the_medicines_report():
    rows = regulatory.ema_medicines((FIXTURE_CACHE / "ema" / "medicines_report.xlsx").read_bytes(), {"Ohtuvayre"})
    assert [(m.status, m.withdrawal_date, m.authorisation_date) for m in rows] == [
        ("Application withdrawn", "2025-10-30", None)]


def test_smpc_section_4_1_names_the_indication():
    body = (FIXTURE_CACHE / "ema_pi" / "nucala.pdf").read_bytes()
    sentences = smpc.indication_sentences(body, ("chronic obstructive pulmonary disease", "copd"))
    assert sentences and "Nucala is indicated in adults as an add-on maintenance treatment" in sentences[0][1]
    assert smpc.indication_sentences(body, ("atopic dermatitis",)) == []


def test_a_table_with_one_trial_per_row_block(labels):
    lab = labels("dupixent")
    parsed = label_parse.parse_label(lab)
    table = next(t for t in parsed.tables if t.caption.startswith("Table 35"))
    values = label_parse.trial_rows(label_parse.table_values(table, "14.6"), {"BOREAS": "", "NOTUS": ""})
    got = {(v.column_path, v.row_label, v.value_text, v.statistic) for v in values}
    assert (("BOREAS", "Placebo (N=471)"), "Rate (exacerbations/year)", "1.10", None) in got
    assert (("NOTUS", "DUPIXENT 300 mg Q2W (N=470)"), "Rate Ratio vs. Placebo (95% CI)", "0.66 (0.54, 0.82)",
            "difference") in got
    assert len({v.locator for v in values}) == len(values)


def test_daliresp_trials_named_by_number(labels):
    parsed = label_parse.parse_label(labels("daliresp"))
    table = next(t for t in parsed.tables if t.caption.startswith("Table 2"))
    values = label_parse.trial_rows(label_parse.table_values(table, "14.1"), {"Trial 5": "", "Trial 6": ""})
    got = {(v.column_path, v.value_text, v.statistic) for v in values}
    assert got == {(("Trial 5", "DALIRESP"), "1.1", None), (("Trial 5", "Placebo"), "1.3", None),
                   (("Trial 5", "DALIRESP"), "0.85", "difference"),
                   (("Trial 6", "DALIRESP"), "1.2", None), (("Trial 6", "Placebo"), "1.5", None),
                   (("Trial 6", "DALIRESP"), "0.82", "difference")}


def test_copd_label_values_beside_the_registry(both_db):
    rows = {(r["acronym"], r["row_label"], r["arm"]): r for r in query.crosscheck(_con(both_db))}
    assert rows[("Trial 5", "Exacerbations Per Patient-Year", "Roflumilast")]["agrees"] is True
    # ENHANCE-1: the label in mL, the registry in litres.
    assert rows[("ENHANCE-1", "LS Mean (95% CI)", "Ensifentrine")]["agrees"] is True
    # BOREAS placebo: 1.10 on the label, 1.01 in the registry. A 0.5 tolerance
    # meant for percentages must not call that agreement.
    assert rows[("BOREAS", "Rate (exacerbations/year)", "Placebo")]["agrees"] is False
    assert rows[("MATINEE", "Exacerbation rate per year", "Mepolizumab 100 mg")]["agrees"] is True
