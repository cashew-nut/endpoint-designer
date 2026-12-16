from endpoint_designer.parse.label import (
    Cell,
    column_arm,
    grid,
    parse_label,
    parse_value,
    table_values,
    trial_for_column,
)

AD_TRIALS = {
    "NCT02277743": "SOLO 1",
    "NCT02277769": "SOLO 2",
    "NCT02260986": "CHRONOS",
    "NCT02395133": "SOLO CONTINUE",
    "NCT03054428": "AD-1526",
    "NCT03345914": "AD-1652",
    "NCT03346434": "AD-1539",
    "NCT04417894": "Liberty-AD-HAFT",
}


def test_finds_the_atopic_dermatitis_section(label):
    pl = parse_label(label)
    secs = pl.sections_for(("atopic dermatitis",))
    assert [s.number for s in secs] == ["14.1"]


def test_cites_each_trial_with_its_acronym(label):
    pl = parse_label(label)
    cited = {c.nct_id: c.acronym for c in pl.citations if c.section == "14.1"}
    assert cited == AD_TRIALS


def test_citation_sentence_is_verbatim_from_the_label(label):
    pl = parse_label(label)
    solo1 = next(c for c in pl.citations if c.nct_id == "NCT02277743")
    assert "SOLO 1 (NCT02277743), SOLO 2 (NCT02277769), and CHRONOS (NCT02260986)" in solo1.sentence
    assert solo1.sentence in pl.text


def test_table_18_values_are_addressed_by_trial_and_arm(label):
    pl = parse_label(label)
    t18 = next(t for t in pl.tables if t.number == 18)
    assert pl.table_sections[18] == "14.1"
    acronyms = {a: n for n, a in AD_TRIALS.items()}
    iga = {
        (trial_for_column(v.column_path, v.caption, acronyms)[0], v.column_path[-1]): v.value_text
        for v in table_values(t18, "14.1")
        if v.row_label == "IGA 0 or 1"
    }
    assert iga[("NCT02277743", "DUPIXENT 300 mg Q2W")] == "38%"
    assert iga[("NCT02277743", "Placebo")] == "10%"
    assert iga[("NCT02277769", "DUPIXENT 300 mg Q2W")] == "36%"
    assert iga[("NCT02277769", "Placebo")] == "9%"


def test_single_trial_table_is_placed_by_its_caption(label):
    pl = parse_label(label)
    t20 = next(t for t in pl.tables if t.number == 20)
    v = table_values(t20, "14.1")[0]
    nct, header = trial_for_column(v.column_path, v.caption, {a: n for n, a in AD_TRIALS.items()})
    assert (nct, header) == ("NCT03054428", None)


def test_rowspan_keeps_subgroup_headers_in_their_columns(label):
    """Table 21's first header cell spans three rows; without rowspan the
    N and weight-band rows shift one column left."""
    pl = parse_label(label)
    t21 = next(t for t in pl.tables if t.number == 21)
    paths = {v.value_text: v.column_path for v in table_values(t21, "14.1") if v.row_label == "IGA 0 or 1"}
    assert column_arm(paths["30%"], None) == ("DUPIXENT 300 mg Q4W + TCS", "<30 kg", 61)
    assert column_arm(paths["10%"], None) == ("Placebo + TCS", "≥30 kg", 62)


def test_grid_fills_colspan_and_rowspan():
    rows = [
        [Cell("", rowspan=2), Cell("SOLO 1", colspan=2)],
        [Cell("drug"), Cell("placebo")],
    ]
    assert grid(rows) == [["", "SOLO 1", "SOLO 1"], ["", "drug", "placebo"]]


def test_parse_value():
    assert parse_value("38%") == (38.0, "%")
    assert parse_value("224") == (224.0, None)
    assert parse_value("24% (13%, 34%)") == (None, None)
