"""`show_graph`: the precedent atlas inside the chat, as an MCP App.

A client that supports MCP Apps (Claude Desktop) reads the page once from
`ui://endpoint-designer/atlas.html` and draws it in a sandboxed frame beside
the tool call. The page then asks for its graph with `graph_data`, a tool only
the page can see, gzipped and in parts: Claude Desktop puts a tool result over
about 150,000 characters into a file, where a page can't read it. The model
gets a short account of what is on screen, and a client without MCP Apps gets
that and the command that draws the same graph as a file.
"""
from __future__ import annotations

import base64
import gzip
import json
import shlex
import threading
from collections import Counter, OrderedDict
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from pydantic import Field

from mcp.server.apps import APP_MIME_TYPE, Apps, client_supports_apps
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resources import TextResource
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from . import graph, query

ATLAS_URI = "ui://endpoint-designer/atlas.html"
TOOLS = ("show_graph", "graph_data")  # for a person looking at a screen: no use to a headless run
PART_CHARS = 100_000
_KEEP = 6  # graphs kept ready, so that the parts of one are drawn once
_MAX_TRIALS = 40  # named to the model; the page has them all
_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

Focus = Annotated[str | None, Field(description="what to centre on: a product (dupilumab), a trial (SOLO 1, NCT id), "
                                                "a measurement (IGA) or an indication (copd). Leave out for the "
                                                "whole database, which is crowded")]
Indication = Annotated[str | None, Field(description="keep only this indication: atopic_dermatitis, copd, nsclc, or a "
                                                     "word of its name")]


def graph_app(db: Path, connection: Callable[[], AbstractContextManager[Any]]) -> Apps:
    """The extension that adds the page and its two tools to the server."""
    apps = Apps()
    kept: OrderedDict[tuple, tuple[graph.Graph, str]] = OrderedDict()
    lock = threading.Lock()

    def version() -> str:
        """Changes when the database file does."""
        try:
            st = db.stat()
        except FileNotFoundError:
            return ""  # `connection` says what to do about it
        return f"{st.st_mtime_ns:x}-{st.st_size:x}"

    def drawn(con, focus: str | None, indication: str | None) -> graph.Graph:
        key = (version(), focus, indication)
        with lock:
            if key in kept:
                kept.move_to_end(key)
                return kept[key][0]
        g = graph.neighbourhood(con, focus, indication=indication)
        packed = base64.b64encode(gzip.compress(graph.page_data(g).encode("utf-8"), 6)).decode("ascii")
        with lock:
            kept[key] = (g, packed)
            while len(kept) > _KEEP:
                kept.popitem(last=False)
        return g

    def packed(focus: str | None, indication: str | None) -> tuple[str, str]:
        """The graph's data for the page, with the database version it is from."""
        with connection() as con:
            v = version()
            g = drawn(con, focus, indication)
        with lock:
            hit = kept.get((v, focus, indication))
        if hit is None or hit[0] is not g:
            raise ToolError("the database changed while the graph was read: ask for it again")
        return v, hit[1]

    @apps.tool(resource_uri=ATLAS_URI, title="Show the precedent graph", annotations=_READ_ONLY)
    def show_graph(
        ctx: Context,
        focus: Focus = None,
        indication: Indication = None,
        select: Annotated[str | None, Field(description="a product, trial, measurement or indication in that graph to "
                                                        "highlight and open the details of; default the focus")] = None,
        view: Annotated[Literal["network", "strata", "matrix"], Field(
            description="network: laid out by its links; strata: columns from indication to endpoint; matrix: "
                        "products by endpoint concept")] = "network",
        secondary: Annotated[bool, Field(description="also draw secondary endpoints when it opens (the user can "
                                                     "switch them on)")] = False,
    ) -> CallToolResult:
        """Show the user the precedent graph, interactive, in the chat: products, FDA and EMA decisions, trials,
        endpoint concepts, regulator comments and abstracts, linked, each number down to its quoted passage. Use it
        when the user asks to see, show, draw, map or explore precedent, or when a picture of who used which endpoint
        would help. Prefer a focus to the whole database. Call it again to move to another part of the graph. The
        answer lists what is on screen; use the other tools for the numbers."""
        focus, indication, select = (_clean(x) for x in (focus, indication, select))
        with connection() as con:
            g = drawn(con, focus, indication)
            chosen = _find(con, g, select) if select else None
        what = {"focus": focus, "indication": indication, "secondary": secondary, "view": view, "select": chosen}
        told = _account(g, view, secondary, chosen)
        if client_supports_apps(ctx):
            told["note"] = ("The user has this graph on screen and can click, search and filter it. Say what stands "
                            "out rather than listing it. What they select reaches you with their next message.")
        else:
            args = " ".join(shlex.quote(x) for x in ([focus] if focus else [])
                            + (["--indication", indication] if indication else [])
                            + (["--secondary"] if secondary else []))
            told["note"] = ("This client did not say it can show the graph in the chat, so the user may not see it. "
                            f"`uv run designer graph {args}`".rstrip(" `") + "` writes it as an HTML page to open "
                            "in a browser.")
        return CallToolResult(content=[TextContent(type="text", text=_json(told))],
                              structured_content={"graph": {k: v for k, v in what.items() if v is not None}})

    @apps.tool(resource_uri=ATLAS_URI, visibility=["app"], title="Load the graph's data", annotations=_READ_ONLY)
    def graph_data(
        focus: Focus = None,
        indication: Indication = None,
        part: Annotated[int, Field(ge=0, description="which part, from 0")] = 0,
    ) -> CallToolResult:
        """For the graph page itself, not for answering: one part of the graph's data (base64 of gzipped JSON)."""
        v, data = packed(_clean(focus), _clean(indication))
        parts = max(1, -(-len(data) // PART_CHARS))
        if part >= parts:
            raise ToolError(f"part {part} of {parts}")
        return CallToolResult(content=[TextContent(type="text", text=_json({
            "version": v, "part": part, "parts": parts,
            "data": data[part * PART_CHARS:(part + 1) * PART_CHARS]}))])

    # preferredDisplayMode is Claude's own addition: open beside the chat where there is a side panel.
    apps.add_resource(TextResource(
        uri=ATLAS_URI, name="precedent-atlas", title="Precedent atlas",
        description="The precedent graph as an interactive page, opened by show_graph.",
        mime_type=APP_MIME_TYPE, text=graph.render_app_html(),
        meta={"ui": {"prefersBorder": True, "preferredDisplayMode": "fullscreen",
                     "permissions": {"clipboardWrite": {}}}}))
    return apps


def _clean(s: str | None) -> str | None:
    return (s or "").strip() or None


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":"))


def _find(con, g: graph.Graph, name: str) -> str:
    """The node of the drawn graph that `name` means."""
    try:
        ids = graph._resolve_focus(con, g, name)[1] & set(g.nodes)
    except query.NotFound:
        ids = set()
    if not ids:
        try:
            ids = {f"ind:{query.resolve_indication(con, name)}"} & set(g.nodes)
        except query.NotFound:
            pass
    if not ids:
        raise query.NotFound(f"{name!r} is not in this graph ({g.title}): make it the focus, or widen the graph")
    # IGA also means vIGA-AD: the one most trials used.
    return min(ids, key=lambda n: (-len(g.neighbours(n, "trial")), n))


def _account(g: graph.Graph, view: str, secondary: bool, chosen: str | None) -> dict:
    """What is on screen, for the model: counts, and the trials with their primary endpoints."""
    label = lambda n: g.nodes[n]["label"]  # noqa: E731
    measures: dict[str, set[str]] = {}
    products: dict[str, set[str]] = {}
    for e in g.edges.values():
        if e["rel"] == "MEASURES" and e["level"] == "primary":
            measures.setdefault(e["source"], set()).add(label(e["target"]))
        elif e["rel"] == "TESTED_IN":
            products.setdefault(e["target"], set()).add(label(e["source"]))
    # Without secondary endpoints the page leaves out the concepts only they use.
    on_screen = {m for ms in measures.values() for m in ms}
    counts = Counter(n["type"] for n in g.nodes.values()
                     if secondary or n["type"] != "measurement" or n["label"] in on_screen)
    trials = sorted((n for n, d in g.nodes.items() if d["type"] == "trial"),
                    key=lambda n: (not g.nodes[n].get("focus"), sorted(products.get(n, ())), label(n)))
    out = {
        "shown": g.title, "view": view, "built_at": g.built_at, "counts": dict(counts),
        "selected": label(chosen) if chosen else None,
        "trials": [{"trial": label(t), "nct_id": g.nodes[t]["detail"].get("nct_id"),
                    "products": sorted(products.get(t, ())), "primary_endpoints": sorted(measures.get(t, ()))}
                   for t in trials[:_MAX_TRIALS]],
        "trials_not_listed": max(0, len(trials) - _MAX_TRIALS) or None,
    }
    return {k: v for k, v in out.items() if v is not None}
