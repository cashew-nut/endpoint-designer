"""The endpoint selection workflow's tools (selection.py) and the registered
trial design they rest on (build.arm_kinds and friends)."""
from __future__ import annotations

import json

import duckdb
import pytest

from endpoint_designer import selection as S
from endpoint_designer.build import arm_kinds, background_of, control_of
from endpoint_designer.query import NotFound


@pytest.fixture(scope="module")
def con(both_db):
    c = duckdb.connect(str(both_db), read_only=True)
    yield c
    c.close()


def _arms(*arms):
    return [{"label": label, "type": t, "interventions": list(iv)} for label, t, iv in arms]


def test_arm_kinds_see_past_loose_arm_types():
    # SOLO 1 registers its placebo arm as EXPERIMENTAL.
    solo = _arms(("Placebo", "EXPERIMENTAL", ["Drug: Placebo (for Dupilumab)"]),
                 ("Dupilumab q2w", "EXPERIMENTAL", ["Drug: Dupilumab", "Drug: Placebo (for Dupilumab)"]))
    assert arm_kinds(solo, ("dupilumab",)) == ["placebo", "experimental"]
    # Roflumilast's Trial 5 registers the test drug as ACTIVE_COMPARATOR.
    trial5 = _arms(("Roflumilast", "ACTIVE_COMPARATOR", ["Drug: Roflumilast"]),
                   ("Placebo", "PLACEBO_COMPARATOR", ["Drug: Placebo"]))
    assert arm_kinds(trial5, ("roflumilast", "BY217")) == ["experimental", "placebo"]
    # A placebo arm that switches to the drug later stays the placebo arm (Measure Up 1).
    measure = _arms(("Placebo / Upadacitinib", "PLACEBO_COMPARATOR",
                     ["Drug: Placebo for Upadacitinib", "Drug: Upadacitinib"]),
                    ("Upadacitinib 15 mg", "EXPERIMENTAL", ["Drug: Upadacitinib"]))
    assert arm_kinds(measure, ("upadacitinib",)) == ["placebo", "experimental"]
    # Chemotherapy control typed EXPERIMENTAL: the product is found elsewhere, so it is the active control.
    cm227 = _arms(("Nivolumab", "EXPERIMENTAL", ["Biological: Nivolumab"]),
                  ("Chemotherapy", "EXPERIMENTAL", ["Drug: Carboplatin", "Drug: Pemetrexed"]))
    kinds = arm_kinds(cm227, ("nivolumab", "BMS-936558"))
    assert kinds == ["experimental", "active"]
    assert control_of([{"kind": k} for k in kinds]) == "active"


def test_background_therapy_is_what_every_arm_gets():
    # KEYNOTE-407: pembrolizumab or saline on top of the same chemotherapy.
    kn407 = _arms(("Pembrolizumab + Chemotherapy", "EXPERIMENTAL",
                   ["Biological: Pembrolizumab", "Drug: Paclitaxel", "Drug: Carboplatin"]),
                  ("Placebo + Chemotherapy", "ACTIVE_COMPARATOR",
                   ["Drug: Paclitaxel", "Drug: Carboplatin", "Drug: Saline placebo for pembrolizumab"]))
    assert arm_kinds(kn407, ("pembrolizumab",)) == ["experimental", "placebo"]
    assert background_of(kn407, ("pembrolizumab",)) == ["Drug: Carboplatin", "Drug: Paclitaxel"]
    # PAPILLON: the chemotherapy alone is the control arm.
    papillon = _arms(("Amivantamab + Chemotherapy", "EXPERIMENTAL",
                      ["Drug: Amivantamab", "Drug: Pemetrexed", "Drug: Carboplatin"]),
                     ("Chemotherapy Alone", "EXPERIMENTAL", ["Drug: Carboplatin", "Drug: Pemetrexed"]))
    assert arm_kinds(papillon, ("amivantamab",)) == ["experimental", "active"]


def test_trials_carry_their_design_and_its_passage(con):
    rows = {r[0]: r[1:] for r in con.execute("""
        SELECT acronym, control, background, allocation, design_passage_id FROM graph.trial
        WHERE acronym IN ('SOLO 1', 'CHRONOS', 'JADE Compare', 'KEYNOTE-407', 'PAPILLON')""").fetchall()}
    assert rows["SOLO 1"][0] == "placebo" and json.loads(rows["SOLO 1"][1]) == []
    assert rows["SOLO 1"][2] == "RANDOMIZED"
    assert rows["CHRONOS"][0] == "placebo" and "Topical Corticosteroid" in rows["CHRONOS"][1]
    assert rows["JADE Compare"][0] == "placebo_and_active"  # dupilumab as the active comparator
    assert rows["KEYNOTE-407"][0] == "placebo" and "Carboplatin" in rows["KEYNOTE-407"][1]
    assert rows["PAPILLON"][0] == "active"
    pid = rows["SOLO 1"][3]
    locator = con.execute("SELECT locator FROM graph.passage WHERE passage_id = ?", [pid]).fetchone()[0]
    assert "designModule" in locator


@pytest.mark.parametrize("words, class_id", [
    ("anti-IL-13 antibody", "il13_inhibitor"),
    ("IL-4Ra antibody", "il4_il13_inhibitor"),
    ("PD-1 antibody", "pd1_inhibitor"),
    ("EGFR TKI", "egfr_inhibitor"),
    ("anti-OX40 antibody", "ox40_pathway_inhibitor"),
    ("JAK inhibitor", "jak_inhibitor"),
])
def test_a_drug_class_resolves_from_everyday_words(con, words, class_id):
    assert S.resolve_class(con, words)["id"] == class_id


def test_a_brief_resolves_and_says_what_it_could_not(con):
    b = S.resolve_brief(con, "moderate to severe atopic dermatitis", "IL-13 antibody",
                        "IGA of 0 or 1 and a reduction of at least 2 points", "week 16")
    assert b["indication"]["indication_id"] == "atopic_dermatitis"
    assert set(b["drug_class"]["products_same_class"]) >= {"Adtralza", "Ebglyss"}
    assert "Dupixent" in b["drug_class"]["products_same_family"]
    ep = b["endpoint"]
    assert ep["measurement_id"] == "physicians_global_assessment_skin" and ep["week"] == "16"
    assert ep["criterion"] == "change ≥2 and score ≤1"

    out = S.resolve_brief(con, "plaque psoriasis", "IL-23 antibody")
    assert out["unresolved"][0]["indication"] == "plaque psoriasis"
    assert out["drug_class"]["precedent_level"] == "indication"


def test_precedent_falls_back_from_the_class_to_its_family(con):
    p, level, _ = S.precedent_by_class(con, "IGA", "IL-13 antibody", indication="atopic")
    assert level == "same_class" and {r.product for r in p.rows} == {"Adtralza", "Ebglyss"}
    p, level, _ = S.precedent_by_class(con, "exacerbation", "TSLP antibody", indication="copd")
    assert level == "all_classes" and {"Dupixent", "Daxas"} <= {r.product for r in p.rows}


def test_the_landscape_ranks_what_regulators_reported(con):
    L = S.landscape(con, "atopic dermatitis", "IL-13 antibody")
    top = L["candidates"][0]
    assert "Global Assessment" in top["family"] and top["form_id"] == "responder_proportion"
    assert max(top["timepoints_weeks"], key=top["timepoints_weeks"].get) == "16"
    assert "ECZTRA 1" in top["same_class_trials"]
    families = [c["family"] for c in L["candidates"]]
    assert any("EASI" in f for f in families[:3])
    with pytest.raises(NotFound, match="this database has"):
        S.landscape(con, "plaque psoriasis")


def test_check_design_names_each_departure_from_precedent(con):
    C = S.check_design(con, "IGA of 0 or 1 and a reduction of at least 2 points", "atopic dermatitis",
                       timepoint="week 16", control="placebo")
    lines = {t["trial"]: t["dimensions"] for t in C["trials"]}
    assert lines["SOLO 1"] == {"measurement": "matches", "timepoint": "matches", "criterion": "matches",
                               "control": "matches"}
    assert lines["JADE Mono-1"]["timepoint"] == "week 12"
    assert lines["ECZTRA 1"]["criterion"].startswith("broader")  # IGA 0/1 with no 2-point clause
    assert lines["Measure Up 1"]["measurement"] == "variant: viga_ad"
    assert "SOLO 1" in C["trials_matching_every_dimension"]
    assert C["summary"]["timepoint"]["matches"] < C["summary"]["timepoint"]["of"]

    novel = S.check_design(con, "time to first flare", "atopic dermatitis")
    assert not novel.get("trials") and "justif" in novel["note"]


def test_planning_numbers_summarise_the_comparator_and_the_effect(con):
    P = S.planning_numbers(con, "IGA", "atopic dermatitis", week="16", primary_only=True,
                           criterion="IGA of 0 or 1 and a reduction of at least 2 points")
    s = P["summary"]
    assert s["unit"] == "%" and s["trials"] >= 5
    assert 5 < s["comparator"]["median"] < 20 < s["active_arms"]["median"] < 50
    assert s["sample_size_sketch"]["n_per_arm"] > 0
    for t in P["trials"]:
        assert all(a["passage_id"] for a in t["comparator"] + t["active"])

    wrong = S.planning_numbers(con, "IGA", "atopic dermatitis", week="16", criterion="IGA of 0 or 1 and a reduction of at least 3 points")
    assert not wrong["trials"] and "Criteria on this endpoint" in wrong["note"]

    copd = S.planning_numbers(con, "exacerbation", "copd", form="event_rate", primary_only=True)
    assert copd["summary"]["unit"] == "events per patient-year"
    assert 0.5 < copd["summary"]["rate_ratio"]["median"] < 1
    assert copd["summary"]["sample_size_sketch"]["n_per_arm"] is None


def test_sample_size_formulas():
    assert S.n_per_arm_proportions(0.1, 0.3) == 82  # 90% power, two-sided 5%
    assert S.n_per_arm_proportions(0.1, 0.3, power=0.8) == 62
    assert S.n_per_arm_means(0.5, 1.0) == 85
    assert S.n_per_arm_proportions(0.3, 0.3) is None


def test_describe_endpoint_lists_the_variants(con):
    d = S.describe_endpoint(con, "IGA")
    ids = {m["id"] for m in d["measurements"]}
    assert {"physicians_global_assessment_skin", "viga_ad"} <= ids


def test_a_database_from_an_older_version_asks_for_a_rebuild(both_db, tmp_path, monkeypatch):
    import shutil
    import sys

    from endpoint_designer import query
    from endpoint_designer.cli import main

    old = tmp_path / "old.duckdb"
    shutil.copy(both_db, old)
    c = duckdb.connect(str(old))
    c.execute("ALTER TABLE graph.trial DROP COLUMN control")
    c.close()
    with pytest.raises(query.StaleDatabase, match=r"no trial\.control.*designer build"):
        query.connect(old)
    query.connect(both_db).close()  # a current build opens

    monkeypatch.setattr(sys, "argv", ["designer", "trial", "SOLO 1", "--db", str(old)])
    with pytest.raises(SystemExit) as exit_:
        main()
    assert exit_.value.code == 2
