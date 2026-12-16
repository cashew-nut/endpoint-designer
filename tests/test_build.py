"""The Dupixent vertical slice, built offline from recorded payloads."""
import duckdb
import pytest

from endpoint_designer import query


@pytest.fixture(scope="module")
def con(built_db):
    c = query.connect(built_db)
    yield c
    c.close()


def test_every_edge_has_evidence_that_exists(con):
    orphans = con.execute("""
        SELECT count(*) FROM graph.edge e LEFT JOIN graph.passage p USING (passage_id)
        WHERE p.passage_id IS NULL""").fetchone()[0]
    assert orphans == 0
    dangling = con.execute("""
        SELECT count(*) FROM graph.passage p LEFT JOIN graph.document d USING (doc_id)
        WHERE d.doc_id IS NULL""").fetchone()[0]
    assert dangling == 0


def test_trace_reproduces_the_worked_example(con):
    t = query.trace(con, "dupilumab")
    assert t.product["name"] == "Dupixent"
    decisions = {(d["agency"], d["kind"], d["action_date"]) for d in t.decisions}
    assert ("FDA", "approval", "2017-03-28") in decisions
    assert ("FDA", "efficacy_supplement", "2019-03-11") in decisions
    assert ("EMA", "marketing_authorisation", "2017-09-26") in decisions
    assert any("moderate-to-severe atopic dermatitis" in p["text"] for p in t.indication_passages)

    solo1 = next(tr for tr in t.trials if tr.nct_id == "NCT02277743")
    assert solo1.acronym == "SOLO 1"
    primary = next(ep for ep in solo1.endpoints if ep.level == "primary")
    assert 'IGA) Score of "0" or "1"' in primary.registered_text
    by = {(v.source, v.arm): v.value for v in primary.values}
    assert by[("ctgov", "Dupilumab 300 mg q2w")] == "37.9"
    assert by[("ctgov", "Placebo")] == "10.3"
    # The label's numbers sit on the same registered endpoint and the same arms.
    assert by[("fda_label", "Dupilumab 300 mg q2w")] == "38%"
    assert by[("fda_label", "Placebo")] == "10%"
    # ...and the weekly arm the label leaves out is still there from the registry.
    assert ("ctgov", "Dupilumab 300 mg qw") in by
    assert any(p["pmid"] == "27690741" and p["registry_type"] == "RESULT" for p in solo1.publications)


def test_solo1_primary_conforms_as_a_compound_responder(con):
    """IGA 0/1 AND a >=2-point drop, as a responder proportion where higher is
    better; CHRONOS's "Baseline to Week 16" time frame does not turn it into a
    change from baseline."""
    t = query.trace(con, "dupilumab")
    for nct in ("NCT02277743", "NCT02277769", "NCT02260986"):
        trial = next(tr for tr in t.trials if tr.nct_id == nct)
        primary = next(ep for ep in trial.endpoints
                       if ep.level == "primary" and "Week 16" in ep.registered_text)
        c = primary.conformed
        assert (c["measurement_id"], c["form_id"], c["direction_id"]) == (
            "physicians_global_assessment_skin", "responder_proportion", "increase_is_better"), nct
        assert [(x["kind"], x["comparator"], x["value"]) for x in c["threshold_components"]] == [
            ("absolute", "<=", 1.0), ("change", ">=", 2.0)], nct


def test_label_pruritus_rows_land_on_the_responder_not_the_time_to_event(con):
    rows = con.execute("""
        SELECT r.trial_id, te.registered_text FROM graph.result r
        JOIN graph.trial_endpoint te USING (trial_endpoint_id)
        WHERE r.source = 'fda_label' AND r.row_label LIKE 'Peak Pruritus NRS (≥4-point%'""").fetchall()
    assert rows
    assert all(text.startswith("Percentage of Participants") and "≥4" in text for _, text in rows), rows


def test_solo2_label_and_registry_side_by_side(con):
    t = query.trace(con, "Dupixent")
    solo2 = next(tr for tr in t.trials if tr.nct_id == "NCT02277769")
    primary = next(ep for ep in solo2.endpoints if ep.level == "primary")
    by = {(v.source, v.arm): v.value for v in primary.values}
    assert (by[("ctgov", "Placebo")], by[("fda_label", "Placebo")]) == ("8.5", "9%")
    assert (by[("ctgov", "Dupilumab 300 mg q2w")], by[("fda_label", "Dupilumab 300 mg q2w")]) == ("36.1", "36%")


def test_label_and_registry_agree_wherever_both_report(con):
    rows = query.crosscheck(con)
    assert len(rows) >= 30
    label = [r for r in rows if r["source"] == "fda_label"]
    assert all(r["agrees"] for r in label), [r for r in label if not r["agrees"]]
    # The EU SmPC's DLQI means differ from the registry's by 0.3 to 0.4 points
    # (-5.3 against -5.6): a different analysis, not rounding. Everything else agrees.
    differ = {(r["acronym"], r["row_label"].split(",")[0]) for r in rows if not r["agrees"]}
    assert differ <= {("SOLO 1", "DLQI"), ("SOLO 2", "DLQI")}, differ


def test_subgroup_columns_are_not_merged_into_whole_arms(con):
    arms = {r[0] for r in con.execute(
        "SELECT title FROM graph.arm WHERE trial_id = 'NCT03345914'").fetchall()}
    assert {"Placebo + TCS [<30 kg]", "Placebo + TCS [≥30 kg]"} <= arms


def test_label_cites_only_the_indications_trials(con):
    cited = {r[0] for r in con.execute(
        "SELECT dst_id FROM graph.edge WHERE rel = 'CITES'").fetchall()}
    assert cited == {"NCT02277743", "NCT02277769", "NCT02260986", "NCT02395133",
                     "NCT03054428", "NCT03345914", "NCT03346434", "NCT04417894"}


def test_build_is_reproducible(built_db, fixture_cache, tmp_path):
    from endpoint_designer.build import build
    from endpoint_designer.cache import Cache
    from endpoint_designer.scope import get_scope

    again = tmp_path / "again.duckdb"
    build(get_scope("dupixent"), Cache(fixture_cache), again, offline=True, model="rules")
    q = "SELECT edge_ids FROM (SELECT list(src_id || rel || dst_id ORDER BY src_id, rel, dst_id) AS edge_ids FROM graph.edge)"
    a = duckdb.connect(str(built_db), read_only=True).execute(q).fetchone()
    b = duckdb.connect(str(again), read_only=True).execute(q).fetchone()
    assert a == b
