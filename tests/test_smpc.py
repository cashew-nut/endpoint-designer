"""EU SmPC efficacy tables: read from the recorded (trimmed) PDFs, placed on
trials, arms and registered endpoints, and cross-checked with the registry."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from endpoint_designer import query
from endpoint_designer.parse import smpc

FIXTURE_CACHE = Path(__file__).parent / "fixtures" / "cache"
AD = ("atopic dermatitis",)


@pytest.fixture(scope="module")
def dupixent_tables():
    return smpc.parse_smpc((FIXTURE_CACHE / "ema_pi" / "dupixent.pdf").read_bytes(), AD)


def test_dupixent_tables_are_the_atopic_dermatitis_ones(dupixent_tables):
    numbers = [t.number for t in dupixent_tables]
    assert numbers[:2] == [9, 10]
    assert all(n <= 15 for n in numbers)  # Table 16 on is asthma
    assert "monotherapy at week 16" in dupixent_tables[0].caption


def test_header_path_names_trial_and_arm(dupixent_tables):
    t9 = dupixent_tables[0]
    iga = {v.column_path: v for v in t9.values if v.row_label.startswith("IGA 0 or 1")}
    v = iga[("SOLO 1 Week 16", "(FAS)", "Dupilumab 300 mg Q2W")]
    assert v.value_num == 37.9 and v.unit == "%"
    # A superscript footnote mark ("37.9 %g") is not part of the value.
    assert v.value_text == "37.9 %"
    assert ("CHRONOS", "Week 52 (FAS Week 52)", "Placebo + TCS") in iga


def test_other_indications_are_left_out():
    tables = smpc.parse_smpc((FIXTURE_CACHE / "ema_pi" / "nemluvio.pdf").read_bytes(), AD)
    assert tables and not any("OLYMPIA" in " ".join(v.column_path) for t in tables for v in t.values)
    rinvoq = smpc.parse_smpc((FIXTURE_CACHE / "ema_pi" / "rinvoq.pdf").read_bytes(), AD)
    assert {t.number for t in rinvoq} == {14, 15, 24}  # Table 16 on is alopecia areata, vitiligo...
    assert not any("SELECT" in " ".join(v.column_path) for t in rinvoq for v in t.values)  # rheumatoid arthritis


def test_trial_names_and_matching():
    names = smpc.trial_names("JADE Mono-1", "B7451012", ["2017-003651-29"])
    assert "Mono-1" in names and "2017-003651-29" not in names
    assert "AD-1526" in smpc.trial_names(None, "R668-AD-1526")
    trials = {"NCT1": ["ECZTRA 1"], "NCT2": ["ECZTRA 2"], "NCT3": ["SOLO 1"]}
    # The innermost header wins over a banner naming another trial.
    assert smpc.trial_for_path(("ECZTRA 2 (FAS) Monotherapy", "ECZTRA 1", "Placebo"), "", trials)[0] == "NCT1"
    assert smpc.trial_for_path(("SOLO 1 Week 16", "Placebo"), "", trials) == ("NCT3", "SOLO 1 Week 16")
    assert smpc.trial_for_path(("SOLO 12",), "", trials) == (None, None)


def test_column_arm():
    assert smpc.column_arm(("MEASURE UP 1", "UPA 15 mg"), "MEASURE UP 1", ["Measure Up 1"], "upadacitinib") == (
        "upadacitinib 15 mg", None, None)
    assert smpc.column_arm(("BREEZE-AD1", "PBO"), "BREEZE-AD1", ["BREEZE-AD1"], "baricitinib")[0] == "Placebo"
    arm, sub, n = smpc.column_arm(("Dupilumab 200 mg Q2W + TCS (N=59) ≥ 30 kg",), None, [], "dupilumab")
    assert (arm, sub, n) == ("Dupilumab 200 mg Q2W + TCS", "≥ 30 kg", 59)


def test_smpc_values_sit_beside_the_registry(ad_db):
    con = duckdb.connect(str(ad_db), read_only=True)
    rows = [r for r in query.crosscheck(con) if r["source"] == "ema_smpc"]
    assert len(rows) >= 150
    bad = [r for r in rows if not r["agrees"]]
    # Only DLQI means differ (by 0.1 to 0.7 points): the SmPC and the registry
    # report different analyses of it. Compared to the SmPC's own rounding.
    assert len(bad) <= 9 and all(r["row_label"].startswith("DLQI") for r in bad), bad
    solo1 = [r for r in rows if r["acronym"] == "SOLO 1" and r["level"] == "primary" and r["row_label"].startswith("IGA")]
    assert {r["label_value"] for r in solo1} == {"10.3 %", "37.9 %"}


def test_placebo_column_goes_to_the_placebo_arm(ad_db):
    con = duckdb.connect(str(ad_db), read_only=True)
    roles = con.execute("""
        SELECT DISTINCT a.role FROM graph.result r JOIN graph.arm a USING (arm_id)
        JOIN graph.passage p USING (passage_id)
        WHERE r.source = 'ema_smpc' AND p.text LIKE '%ARCADIA 1 / Placebo%'""").fetchall()
    assert roles == [("placebo",)]


def test_smpc_is_a_document_of_the_ema_application(ad_db):
    con = duckdb.connect(str(ad_db), read_only=True)
    n = con.execute("""
        SELECT count(*) FROM graph.edge e JOIN graph.document d ON d.doc_id = e.dst_id
        WHERE e.rel = 'HAS_DOCUMENT' AND d.kind = 'eu_smpc'""").fetchone()[0]
    assert n == 7
