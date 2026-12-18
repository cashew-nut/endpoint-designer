"""FDA guidances and EMA guidelines: fetched whole, tied to the indications
they apply to, searchable, and served by `find_guidance` and `designer
guidance`."""
from __future__ import annotations

import json

from endpoint_designer import query
from endpoint_designer.parse import regulator
from endpoint_designer.scope import GUIDANCE, SCOPES, guidance_for


def test_each_guidance_applies_where_it_should():
    keys = lambda name: {g.key for g in guidance_for([SCOPES[name]])}
    assert keys("copd") == {"fda_copd_sgrq", "ema_copd", "fda_ich_e9r1", "fda_multiple_endpoints"}
    assert {"fda_cancer_endpoints", "fda_nsclc_endpoints", "ema_anticancer",
            "fda_oncology_accelerated_approval"} <= keys("nsclc")
    assert keys("atopic_dermatitis") == {"fda_ich_e9r1", "fda_multiple_endpoints"}
    assert len({g.key for g in GUIDANCE}) == len(GUIDANCE)
    assert all(g.agency in ("FDA", "EMA") and g.status in ("final", "draft") for g in GUIDANCE)


def test_guidance_for_an_indication(both_db):
    con = query.connect(both_db)
    g = query.guidance(con, "copd", "SGRQ minimum clinically important difference", limit=3)
    assert g["indication"] == "copd"
    assert {(d["agency"], d["reference"]) for d in g["documents"]} >= {
        ("FDA", "FDA-2017-D-6821"), ("EMA", "EMA/CHMP/483572/2012-corr1")}
    top = g["passages"][0]
    assert "4 units" in top["text"] and top["document"].startswith("Chronic Obstructive Pulmonary Disease: Use")
    # Every passage it returns belongs to this indication's guidance, and opens.
    assert {p["document"] for p in g["passages"]} <= {d["title"] for d in g["documents"]}
    assert query.passage(con, top["passage_id"])["document_kind"] == "guidance"

    onc = query.guidance(con, "nsclc", "response rate single-arm accelerated approval", limit=5)
    assert any(d["status"] == "draft" for d in onc["documents"])
    assert not any("Pulmonary" in p["document"] for p in onc["passages"])
    # Atopic dermatitis has no guidance of its own: the statistics guidance only.
    ad = query.guidance(con, "atopic")
    e9 = ("E9(R1) Statistical Principles for Clinical Trials: Addendum: Estimands and Sensitivity Analysis in "
          "Clinical Trials")
    assert {d["title"] for d in ad["documents"]} == {"Multiple Endpoints in Clinical Trials", e9}
    # Search sees guidance as its own kind of document.
    hits = query.search(con, "exacerbation definition", group="guidance", limit=5)
    assert hits and all(h.group == "guidance" for h in hits)


def test_margin_line_numbers_are_stripped():
    page = "\n".join(f"{n} {t}" for n, t in enumerate([
        "Response rate is a marker of drug activity because malignant tumors do not typically",
        "regress on their own, and because this endpoint can be interpreted in a single-arm",
        "trial without a comparator.", "",
        "Endpoints: in oncology, response rate is the most frequently used endpoint to support",
        "accelerated approval when the approval is based on data from single-arm trials, and",
        "appropriate criteria for response should be used, with a duration of response that",
        "is clinically meaningful in the setting studied, assessed by blinded independent",
        "central review."], start=36))
    paras = regulator._paragraphs(page)
    assert paras[0].startswith("Response rate is a marker of drug activity because malignant tumors do not "
                               "typically regress on their own")
    assert not any(c.isdigit() for c in " ".join(paras))
    table = ("12 patients responded\n3 discontinued\n48 weeks of follow-up\nResults were\nconsistent\nacross\n"
             "subgroups\nand sites\noverall")
    assert "12 patients responded" in " ".join(regulator._paragraphs(table))


def test_guidance_cli_and_mcp(both_db):
    from test_mcp import _call
    from typer.testing import CliRunner

    from endpoint_designer.cli import app

    r = CliRunner().invoke(app, ["guidance", "copd", "SGRQ", "--db", str(both_db), "--limit", "2"])
    assert r.exit_code == 0, r.output
    assert "EMA/CHMP/483572/2012-corr1" in r.output and "passage" in r.output

    res = _call(both_db, {"g": ("find_guidance", {"indication": "nsclc", "question": "objective response rate"})})
    is_error, text = res["g"]
    assert not is_error, text
    out = json.loads(text)
    assert out["indication"] == "nsclc" and out["passages"]
    assert all("passage_id" not in d for d in out["documents"])
