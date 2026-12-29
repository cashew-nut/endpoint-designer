"""M6: the lookups behind `designer trial`, `compare`, `search` and `passage`,
the MCP server that exposes them, and the HTML graph view. All against the
offline build of both indications."""
from __future__ import annotations

import asyncio
import base64
import gzip
import json
import re

import pytest
from typer.testing import CliRunner

from endpoint_designer import graph, graph_app, query
from endpoint_designer.cli import app, mcp_config
from endpoint_designer.mcp_server import create_server


@pytest.fixture(scope="module")
def con(both_db):
    c = query.connect(both_db)
    yield c
    c.close()


# ---- query layer ----------------------------------------------------------

def test_resolve_trial_by_name_or_nct_id(con):
    assert query.resolve_trial(con, "NCT02277743") == "NCT02277743"
    assert query.resolve_trial(con, "solo-1") == "NCT02277743"
    assert query.resolve_trial(con, "SOLO 1") == "NCT02277743"
    assert query.resolve_trial(con, "Trial 5") == "NCT00297102"  # Daliresp's label name
    with pytest.raises(query.NotFound, match="did you mean SOLO 1"):
        query.resolve_trial(con, "SOLO")


def test_trial_view_has_products_sources_and_passages(con):
    v = query.trial(con, "SOLO 1")
    assert [p["name"] for p in v.products] == ["Dupixent"]
    assert v.indications == ["Atopic dermatitis"]
    primary = [ep for ep in v.trial.endpoints if ep.level == "primary"]
    assert primary and {x.source for x in primary[0].values} >= {"ctgov", "fda_label"}
    assert all(x.passage_id for ep in v.trial.endpoints for x in ep.values)
    assert any("DUPIXENT" in c["document"] for c in v.label_citations)
    assert v.comments, "the EMA report's IGA comments reach SOLO 1 through its endpoints"


def test_compare_lines_trials_up_on_the_same_endpoint(con):
    c = query.compare(con, ["SOLO 1", "ECZTRA 1", "BREEZE-AD1"], levels=("primary",))
    assert [t["acronym"] for t in c.trials] == ["SOLO 1", "ECZTRA 1", "BREEZE-AD1"]
    top = c.rows[0]
    assert len(top["trials"]) == 3  # IGA 0/1 at week 16 in all three
    assert top["form_id"] == "responder_proportion" and top["timepoint"] == "Week 16"


def test_search_ranks_the_regulators_iga_sentence(con):
    hits = query.search(con, "IGA clinically meaningful outcome", group="regulator", limit=5)
    assert hits and hits[0].group == "regulator"
    assert any("clinically meaningful" in h.text and "IGA" in h.text for h in hits[:3])
    assert all(h.group == "registry" for h in query.search(con, "IGA", group="registry", limit=5))
    assert query.search(con, "the of and") == []  # stop words only


def test_search_by_product(con):
    hits = query.search(con, "exacerbation", product="roflumilast", limit=20)
    assert hits and all("Daxas" in h.products for h in hits)


def test_passage_is_verbatim_with_its_document(con):
    v = query.trial(con, "SOLO 1")
    value = next(x for ep in v.trial.endpoints for x in ep.values if x.source == "fda_label")
    p = query.passage(con, value.passage_id)
    assert p["text"] == value.quote and p["document"] == "DUPIXENT prescribing information"
    assert p["results"] and p["results"][0]["trial"] == "SOLO 1"
    with pytest.raises(query.NotFound):
        query.passage(con, "nope")


def test_overview_lists_every_indication(con):
    o = query.overview(con)
    ids = [i["indication_id"] for i in o["indications"]]
    assert ids == ["atopic_dermatitis", "copd", "nsclc"]  # not the narrower oncology indications
    copd = {p["product"]: p for p in o["indications"][1]["products"]}
    assert "withdrawn" in copd["Ohtuvayre"]["ema"]
    assert o["counts"]["trial"] == 47 + 31


# ---- MCP server -----------------------------------------------------------

TOOLS = {"resolve_brief", "endpoint_landscape", "describe_endpoint", "planning_numbers", "check_design", "specify_usdm",
         "describe_database", "find_precedent", "trace_product", "get_trial", "compare_trials",
         "get_regulatory_comments", "search_evidence", "find_guidance", "get_passage", "check_label_against_registry",
         "show_graph", "graph_data"}


def _call(db, calls):
    from mcp import Client

    async def go():
        async with Client(create_server(db)) as c:
            tools = (await c.list_tools()).tools
            out = {"__tools__": tools}
            for key, (name, args) in calls.items():
                r = await c.call_tool(name, args)
                out[key] = (r.is_error, r.content[0].text)
            return out

    return asyncio.run(go())


def test_mcp_tools_answer_with_quotable_passages(both_db):
    res = _call(both_db, {
        "db": ("describe_database", {}),
        "iga": ("find_precedent", {"measurement": "IGA", "indication": "atopic", "primary_only": True}),
        "copd": ("find_precedent", {"measurement": "exacerbation", "indication": "copd"}),
        "trace": ("trace_product", {"product": "Dupixent"}),
        "trial": ("get_trial", {"trial": "BOREAS"}),
        "cmp": ("compare_trials", {"trials": ["SOLO 1", "SOLO 2"]}),
        "cmts": ("get_regulatory_comments", {"product": "roflumilast"}),
        "search": ("search_evidence", {"text": "exacerbation rate clinical relevance", "source": "regulator"}),
        "check": ("check_label_against_registry", {"trial": "BOREAS", "only_differences": True}),
        "missing": ("get_trial", {"trial": "SOLO"}),
        "bad_measure": ("find_precedent", {"measurement": "nonsense-xyz"}),
    })
    tools = res.pop("__tools__")
    assert {t.name for t in tools} == TOOLS
    assert all(t.annotations and t.annotations.read_only_hint for t in tools)
    assert all(t.description for t in tools)
    for key, (err, text) in res.items():
        if key in ("missing", "bad_measure"):
            assert err, key
        else:
            assert not err, (key, text)
            json.loads(text)
            # Compact enough to sit in a model's context window.
            assert len(text) < 60_000, (key, len(text))
    assert "did you mean SOLO 1" in res["missing"][1]
    assert "no measurement matches" in res["bad_measure"][1]

    iga = json.loads(res["iga"][1])
    products = {p["product"]: p for p in iga["indications"][0]["products"]}
    assert "not approved" in products["Olumiant"]["fda"]  # EMA yes, FDA no in AD
    line = products["Dupixent"]["trials"][0]["endpoints"][0]["values"][0]
    assert re.search(r"· passage [0-9a-f]{16}$", line)

    copd = json.loads(res["copd"][1])
    assert copd["indications"][0]["indication"] == "Chronic obstructive pulmonary disease"
    assert {"Dupixent", "Daxas"} <= {p["product"] for p in copd["indications"][0]["products"]}

    hits = json.loads(res["search"][1])["hits"]
    assert hits and hits[0]["source"] == "regulator"
    passage = _call(both_db, {"p": ("get_passage", {"passage_id": hits[0]["passage_id"]})})["p"]
    assert not passage[0] and json.loads(passage[1])["text"].startswith(hits[0]["text"].rstrip("…")[:80])

    assert json.loads(res["cmts"][1])["count"] >= 1
    assert json.loads(res["check"][1])["summary"]["fda_label"]["placed"] > 0


def test_mcp_tool_reports_a_missing_database(tmp_path):
    res = _call(tmp_path / "none.duckdb", {"x": ("describe_database", {})})
    assert res["x"][0] and "designer build" in res["x"][1]


def test_mcp_config_names_this_checkout(both_db):
    cfg = json.loads(mcp_config(both_db))["mcpServers"]["endpoint-designer"]
    assert cfg["args"][:2] == ["run", "--directory"] and cfg["args"][-1] == str(both_db)
    assert cfg["args"][3:5] == ["designer", "mcp"]


# ---- graph view -----------------------------------------------------------

def test_graph_around_a_trial_shows_its_precedent(con):
    g = graph.neighbourhood(con, "SOLO 1")
    types = {n["type"] for n in g.nodes.values()}
    assert types >= {"product", "decision", "indication", "trial", "measurement"}
    assert g.nodes["trial:NCT02277743"].get("focus")
    # Other AD trials on the same primary measurement, and not COPD.
    assert "trial:NCT03131648" in g.nodes  # ECZTRA 1
    assert "ind:copd" not in g.nodes
    primary = [e for e in g.edges.values() if e["rel"] == "MEASURES" and e["source"] == "trial:NCT02277743"]
    assert primary and primary[0]["endpoints"][0]["values"]


def test_graph_by_indication_and_product(con):
    copd = graph.neighbourhood(con, None, indication="copd")
    assert {n["label"] for n in copd.nodes.values() if n["type"] == "product"} == {
        "Dupixent", "Nucala", "Ohtuvayre", "Daxas", "Tozorakimab", "Itepekimab"}
    assert any(n.get("withdrawn") for n in copd.nodes.values())  # Ohtuvayre's EU application
    dupi = graph.neighbourhood(con, "dupilumab")
    assert {"ind:atopic_dermatitis", "ind:copd"} <= set(dupi.nodes)
    with pytest.raises(query.NotFound):
        graph.neighbourhood(con, "no-such-thing")


def test_graph_html_is_self_contained(con):
    html = graph.render_html(graph.neighbourhood(con, "exacerbation"))
    assert "cytoscape" in html and "<script src" not in html and "https://unpkg" not in html
    data = re.search(r"const DATA = (.*);\n", html).group(1)
    payload = json.loads(data.replace("<\\/", "</"))
    assert payload["elements"] and payload["passages"] and payload["documents"] and "</script" not in data
    assert "__FONT_" not in html and "font/woff2;base64," in html


def test_graph_carries_passages_grades_and_indications(con):
    g = graph.neighbourhood(con, None)
    measures = [e for e in g.edges.values() if e["rel"] == "MEASURES"]
    assert {e["grade"] for e in measures} >= {"label", "registry"}
    assert {e["level"] for e in measures} == {"primary", "secondary"}  # both levels, behind a switch in the page
    # Every number and quote names its passage, and the passage is in the file once.
    pids = set(graph._pids([g.nodes, g.edges]))
    assert pids and pids <= set(g.passages)
    text, locator, doc = g.passages[next(iter(pids))]
    assert text and locator and doc in g.documents
    solo = next(e for e in measures if e["source"] == "trial:NCT02277743" and e["level"] == "primary")
    assert all(v["pid"] in g.passages for ep in solo["endpoints"] for v in ep["values"])
    # Each node knows its indications, so the page can show one at a time.
    assert g.nodes["trial:NCT02277743"]["ind"] == ["ind:atopic_dermatitis"]
    dupixent = next(n for n in g.nodes.values() if n["label"] == "Dupixent")
    assert dupixent["ind"] == ["ind:atopic_dermatitis", "ind:copd"]
    assert g.nodes["trial:NCT02277743"]["detail"]["arms"]
    # Abstracts that numbers were read from are nodes, linked to their trial.
    pubs = [n for n in g.nodes.values() if n["type"] == "publication"]
    assert pubs and all(g.neighbours(p["id"], "trial") for p in pubs)


def test_graph_focus_prefers_an_indication_to_a_measurement_name(con):
    # "copd" is the indication, even though a COPD questionnaire is a measurement.
    copd = graph.neighbourhood(con, "copd")
    assert {n["type"] for n in copd.nodes.values()} >= {"indication", "product", "trial"}
    assert "ind:atopic_dermatitis" not in copd.nodes


def test_cli_trial_compare_search_passage_graph(both_db, tmp_path):
    r = CliRunner()
    out = r.invoke(app, ["trial", "BOREAS", "--db", str(both_db)])
    assert out.exit_code == 0 and "BOREAS" in out.output
    out = r.invoke(app, ["trial", "SOLO", "--db", str(both_db)])
    assert out.exit_code == 1 and "did you mean" in out.output
    out = r.invoke(app, ["compare", "SOLO 1", "SOLO 2", "--primary", "--db", str(both_db)])
    assert out.exit_code == 0 and "SOLO 2" in out.output
    out = r.invoke(app, ["search", "exacerbation", "--source", "regulator", "--json", "--db", str(both_db)])
    found = json.loads(out.output)
    hits = found["hits"]
    assert hits and found["mode"] == "keyword"  # the test databases have no embeddings
    out = r.invoke(app, ["passage", hits[0]["passage_id"], "--db", str(both_db)])
    assert out.exit_code == 0
    html = tmp_path / "g.html"
    out = r.invoke(app, ["graph", "copd", "--db", str(both_db), "--out", str(html)])
    assert out.exit_code == 0 and html.read_text().startswith("<!DOCTYPE html>")


# ---- the graph in the chat (MCP App) ---------------------------------------

def _app_call(db, name, args, supports_apps=True):
    from mcp import Client
    from mcp.client import advertise
    from mcp.server.apps import APP_MIME_TYPE, EXTENSION_ID

    ext = [advertise(EXTENSION_ID, {"mimeTypes": [APP_MIME_TYPE]})] if supports_apps else []

    async def go():
        async with Client(create_server(db), extensions=ext) as c:
            return await c.call_tool(name, args)

    return asyncio.run(go())


def test_show_graph_is_an_mcp_app(both_db):
    from mcp import Client

    async def go():
        async with Client(create_server(both_db)) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            return tools, (await c.read_resource(graph_app.ATLAS_URI)).contents[0]

    tools, page = asyncio.run(go())
    assert tools["show_graph"].meta["ui"] == {"resourceUri": graph_app.ATLAS_URI}
    assert tools["graph_data"].meta["ui"]["visibility"] == ["app"]  # the page's, not the model's
    assert page.mime_type == "text/html;profile=mcp-app" and page.text.startswith("<!DOCTYPE html>")
    assert page.meta["ui"]["preferredDisplayMode"] == "fullscreen"
    # Nothing a host's content policy would block, nothing left to fill in, and no data in it.
    assert "@font-face" not in page.text and "<script src" not in page.text
    assert not re.search(r"__[A-Z]+__", page.text) and "const DATA" not in page.text
    assert "ui/initialize" in page.text


def test_show_graph_tells_the_model_what_is_on_screen(both_db):
    r = _app_call(both_db, "show_graph", {"focus": "IGA", "select": "SOLO 1", "view": "strata"})
    told = json.loads(r.content[0].text)
    assert told["selected"] == "SOLO 1" and told["counts"]["trial"] == len(told["trials"])
    solo = next(t for t in told["trials"] if t["trial"] == "SOLO 1")
    assert solo["products"] == ["Dupixent"] and solo["nct_id"] == "NCT02277743" and solo["primary_endpoints"]
    assert "on screen" in told["note"] and len(r.content[0].text) < 10_000
    assert r.structured_content["graph"] == {"focus": "IGA", "select": "trial:NCT02277743", "view": "strata",
                                             "secondary": False}
    # A client that can't draw it is told how else to see it.
    note = json.loads(_app_call(both_db, "show_graph", {"focus": "SOLO 1"}, False).content[0].text)["note"]
    assert "`uv run designer graph 'SOLO 1'`" in note
    gone = _app_call(both_db, "show_graph", {"focus": "copd", "select": "SOLO 1"})
    assert gone.is_error and "not in this graph" in gone.content[0].text
    assert _app_call(both_db, "show_graph", {"focus": "no-such-thing"}).is_error


def test_graph_data_parts_make_the_graph(both_db, con):
    from mcp import Client

    async def go():
        async with Client(create_server(both_db)) as c:
            async def part(i):
                r = await c.call_tool("graph_data", {"part": i})
                assert not r.is_error and len(r.content[0].text) < 150_000  # Claude Desktop's limit
                return json.loads(r.content[0].text)
            first = await part(0)
            rest = [await part(i) for i in range(1, first["parts"])]
            return [first, *rest], await c.call_tool("graph_data", {"part": first["parts"]})

    parts, beyond = asyncio.run(go())
    assert len(parts) > 1 and len({p["version"] for p in parts}) == 1 and beyond.is_error
    data = json.loads(gzip.decompress(base64.b64decode("".join(p["data"] for p in parts))))
    g = graph.neighbourhood(con, None)
    assert {e["data"]["id"] for e in data["elements"]} == set(g.nodes) | set(g.edges)
    assert data["passages"] == {k: list(v) for k, v in g.passages.items()} and data["documents"] and data["facets"]


def test_mcp_over_stdio(both_db):
    """The real transport: a subprocess whose stdout carries nothing but the
    protocol (any stray print would break Claude Desktop's connection)."""
    import sys

    from mcp import Client, StdioServerParameters

    async def go():
        params = StdioServerParameters(command=sys.executable,
                                       args=["-m", "endpoint_designer.cli", "mcp", "--db", str(both_db)])
        async with Client(params) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            r = await c.call_tool("describe_database", {})
            return names, r

    names, r = asyncio.run(go())
    assert names == TOOLS and not r.is_error and json.loads(r.content[0].text)["counts"]["trial"] == 47 + 31


def test_mcp_serves_the_select_endpoint_workflow(both_db):
    """The workflow as an MCP prompt, and its step tools answering over MCP."""
    from mcp import Client

    async def go():
        async with Client(create_server(both_db)) as c:
            prompts = (await c.list_prompts()).prompts
            got = await c.get_prompt("select_endpoint", {"indication": "atopic dermatitis",
                                                         "drug_class": "IL-13 antibody"})
            land = await c.call_tool("endpoint_landscape", {"indication": "atopic dermatitis",
                                                             "drug_class": "IL-13 antibody"})
            check = await c.call_tool("check_design", {
                "endpoint": "IGA of 0 or 1 and a reduction of at least 2 points",
                "indication": "atopic dermatitis", "timepoint": "week 16", "control": "placebo"})
            prec = await c.call_tool("find_precedent", {"measurement": "IGA", "indication": "atopic",
                                                        "drug_class": "IL-13 antibody", "primary_only": True})
            return prompts, got, land, check, prec

    prompts, got, land, check, prec = asyncio.run(go())
    [p] = [p for p in prompts if p.name == "select_endpoint"]
    assert {a.name for a in p.arguments} == {"indication", "drug_class", "question"}
    text = got.messages[0].content.text
    assert "[passage <id>]" in text and text.endswith("Drug class: IL-13 antibody. Which primary endpoint "
                                                      "should we use, and how should we specify it?")
    assert not land.is_error and "ECZTRA 1" in json.loads(land.content[0].text)["candidates"][0]["same_class_trials"]
    assert not check.is_error and "SOLO 1" in json.loads(check.content[0].text)["trials_matching_every_dimension"]
    body = json.loads(prec.content[0].text)
    assert body["class_level"] == "same_class"
    assert {p["product"] for i in body["indications"] for p in i["products"]} == {"Adtralza", "Ebglyss"}
