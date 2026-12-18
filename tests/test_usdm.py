"""The chosen endpoint as USDM 4.0 (usdm.py): objective, endpoint, estimand."""
from __future__ import annotations

import asyncio
import json

import duckdb
import pytest

from endpoint_designer import query, usdm

IGA = "Proportion of participants with IGA of 0 or 1 and a reduction of at least 2 points from baseline"


@pytest.fixture(scope="module")
def con(both_db):
    c = duckdb.connect(str(both_db), read_only=True)
    yield c
    c.close()


def test_a_designed_endpoint_becomes_an_objective_endpoint_and_estimand(con):
    out = usdm.specify(con, IGA, "atopic dermatitis", timepoint="Week 16", treatment="Drug X 300 mg Q2W",
                       comparator="placebo", intercurrent_events=[
                           {"event": "Use of rescue medication", "strategy": "composite"},
                           {"event": "Treatment discontinuation", "strategy": "treatment_policy"}])
    obj = out["objective"]
    assert obj["instanceType"] == "Objective" and obj["level"]["decode"] == "Primary Objective"
    [ep] = obj["endpoints"]
    assert ep["instanceType"] == "Endpoint" and '<usdm:tag name="measurement"/>' in ep["text"]
    assert ep["description"] == IGA  # the draft's own words stay
    [d] = out["syntaxTemplateDictionaries"]
    assert {m["tag"] for m in d["parameterMaps"]} >= {"measurement", "threshold", "timepoint"}
    assert out["conformed"]["measurement_id"] == "physicians_global_assessment_skin"

    est = out["estimand"]
    assert est["variableOfInterestId"] == ep["id"]
    assert est["analysisPopulationId"] == out["analysisPopulations"][0]["id"]
    assert est["populationSummary"].startswith("Difference in proportions")
    assert [e["label"] for e in est["intercurrentEvents"]] == ["Use of rescue medication",
                                                             "Treatment discontinuation"]
    assert est["intercurrentEvents"][0]["strategy"].startswith("Composite")
    assert "Drug X 300 mg Q2W versus placebo" in est["description"]
    assert out["open"] == []
    assert any("populationSummary" in d for d in out["derived"])
    # One threshold tag in the template: the compound criterion rides along and the tier says so.
    assert out["tier"] == "partial" and "IGA of 0 or 1 and at least 2 points" in out["notes"][0]
    json.dumps(out)


def test_what_nobody_decided_is_listed_as_open(con):
    out = usdm.specify(con, "Progression-free survival assessed by BICR per RECIST 1.1", "nsclc")
    assert out["estimand"]["populationSummary"].startswith("Hazard ratio")
    assert any("intercurrent events" in o for o in out["open"])
    assert any("treatment and comparator" in o for o in out["open"])
    assert out["estimand"]["intercurrentEvents"] == []

    copd = usdm.specify(con, "Annualised rate of moderate or severe COPD exacerbations", "copd",
                        timepoint="over 52 weeks")
    assert copd["estimand"]["populationSummary"].startswith("Ratio of event rates")


def test_bad_input_is_named(con):
    with pytest.raises(query.NotFound, match="strategy must be one of"):
        usdm.specify(con, IGA, "atopic dermatitis", intercurrent_events=[{"event": "x", "strategy": "ignore"}])
    with pytest.raises(query.NotFound, match="this database has"):
        usdm.specify(con, IGA, "plaque psoriasis")


def test_specify_usdm_over_mcp(both_db):
    from mcp import Client

    from endpoint_designer.mcp_server import create_server

    async def go():
        async with Client(create_server(both_db)) as c:
            return await c.call_tool("specify_usdm", {
                "endpoint": IGA, "indication": "atopic_dermatitis", "timepoint": "Week 16",
                "intercurrent_events": [{"event": "rescue medication", "strategy": "composite"}]})

    r = asyncio.run(go())
    assert not r.is_error, r.content[0].text
    body = json.loads(r.content[0].text)
    assert body["estimand"]["intercurrentEvents"][0]["label"] == "rescue medication"


def test_select_usdm_command(both_db):
    from typer.testing import CliRunner

    from endpoint_designer.cli import app

    r = CliRunner().invoke(app, ["select", "usdm", IGA, "--indication", "atopic", "--timepoint", "Week 16",
                                 "--event", "rescue medication=composite", "--db", str(both_db)])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["estimand"]["intercurrentEvents"][0]["strategy"].startswith("Composite")
