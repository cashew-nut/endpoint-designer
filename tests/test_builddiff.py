"""The build diff: what one build changed in the database since the one before."""
import shutil

from endpoint_designer import builddiff, query


def _snap(db):
    con = query.connect(db)
    try:
        return builddiff.snapshot(con)
    finally:
        con.close()


def _snapshot(trials=None, results=None, built_at="2026-12-01T00:00:00+00:00"):
    trials = trials or {}
    results = results or {}
    return {"built_at": built_at, "scope": "atopic_dermatitis",
            "counts": {"trial": len(trials), "result": len(results), "edge": 10},
            "keys": {"trial": trials, "result": results}}


def test_snapshot_counts_every_table_and_names_the_rows(built_db):
    s = _snap(built_db)
    assert s["scope"] == "dupixent" and s["built_at"]
    assert s["counts"]["trial"] == len(s["keys"]["trial"]) == 8
    assert s["counts"]["result"] == len(s["keys"]["result"])
    assert "meta" not in s["counts"] and "edge" in s["counts"]
    assert s["keys"]["trial"]["NCT02277743"] == "NCT02277743 SOLO 1"
    assert "FDA approval Dupixent 2017-03-28" in s["keys"]["decision"].values()
    assert any(label.startswith("easi · responder_proportion · >=75 %") for label in s["keys"]["endpoint"].values())


def test_diff_between_two_builds_names_what_came_and_went(built_db, ad_db):
    small, big = _snap(built_db), _snap(ad_db)
    grown = builddiff.Diff(small, big)
    trials = next(c for c in grown.changes if c.kind == "trial")
    assert "NCT03131648 ECZTRA 1" in trials.added.values()
    assert not trials.removed
    decisions = next(c for c in grown.changes if c.kind == "decision")
    assert any("Adbry" in d or "Ebglyss" in d for d in decisions.added.values())
    counts = {t: (b, a) for t, b, a in grown.counts}
    assert counts["trial"] == (8, 31)

    shrunk = builddiff.Diff(big, small)
    trials = next(c for c in shrunk.changes if c.kind == "trial")
    assert not trials.added and "NCT03131648 ECZTRA 1" in trials.removed.values()
    text = shrunk.markdown("precedent.duckdb")
    assert "## Trials: 0 added, 23 removed" in text
    assert "| trial | 31 | 8 | -23 |" in text


def test_summary_is_short_and_groups_rows_with_one_label():
    before = _snapshot(trials={"NCT1": "NCT1 ALPHA"}, results={"r1": "NCT1 · ctgov"})
    after = _snapshot(trials={"NCT1": "NCT1 ALPHA", "NCT2": "NCT2 BETA"},
                      results={"r1": "NCT1 · ctgov", "r2": "NCT2 · ctgov", "r3": "NCT2 · ctgov"},
                      built_at="2026-12-02T00:00:00+00:00")
    lines = builddiff.Diff(before, after).summary()
    assert lines[0] == "since the build of 2026-12-01T00:00:00+00:00:"
    assert "trials +1 -0  (+NCT2 BETA)" in lines[1]
    assert "results +2 -0  (+NCT2 · ctgov (x2))" in lines[2]
    assert len(lines) == 3  # edge did not move, trial and result are named above

    assert builddiff.Diff(None, after).summary() == ["first build here: nothing to compare with yet"]
    assert builddiff.Diff(after, after).summary() == ["no change since the build of 2026-12-02T00:00:00+00:00"]
    assert "Nothing changed." in builddiff.Diff(after, after).markdown("precedent.duckdb")


def test_a_long_list_is_cut_in_the_report():
    before = _snapshot()
    after = _snapshot(trials={f"NCT{i}": f"NCT{i}" for i in range(12)})
    text = builddiff.Diff(before, after).markdown("precedent.duckdb", limit=5)
    assert text.count("\n- NCT") == 5 and "- ... and 7 more" in text


def test_record_writes_snapshot_and_report_and_read_falls_back_to_the_snapshot(built_db, tmp_path):
    db = tmp_path / "precedent.duckdb"
    shutil.copy(built_db, db)
    previous = builddiff.read(db)  # from the database itself
    assert previous["counts"]["trial"] == 8
    diff = builddiff.record(db, None)
    assert diff.summary() == ["first build here: nothing to compare with yet"]
    assert builddiff.snapshot_path(db).exists()
    assert "First build here" in builddiff.report_path(db).read_text()

    db.unlink()  # deleted to start clean: the snapshot still says what was there
    assert builddiff.read(db)["keys"]["trial"] == previous["keys"]["trial"]
    builddiff.snapshot_path(db).unlink()
    assert builddiff.read(db) is None


def test_designer_build_prints_and_writes_the_diff(built_db, fixture_cache, tmp_path):
    from typer.testing import CliRunner

    from endpoint_designer.cli import app

    db = tmp_path / "precedent.duckdb"
    shutil.copy(built_db, db)  # the previous build: the same scope from the same cache
    r = CliRunner().invoke(app, ["build", "--scope", "dupixent", "--cache", str(fixture_cache), "--db", str(db),
                                 "--offline", "--model", "rules", "--no-graph"])
    assert r.exit_code == 0, r.output
    assert "no change since the build of" in r.output
    assert "Nothing changed." in builddiff.report_path(db).read_text()
