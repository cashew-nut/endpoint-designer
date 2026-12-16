"""The precedent graph as a picture: one self-contained HTML file (Cytoscape.js
inlined) that opens in a browser with no network and no server.

Nodes are indications, products, regulatory decisions, trials, measurements
(the conformed endpoint concept, shared across trials, which is what makes it
a network) and regulator comments. Clicking a node or an edge shows what the
database holds for it, with the quote behind each number.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from importlib import resources

from . import query

_DECISION_WORD = {"approval": "approval", "efficacy_supplement": "supplement",
                  "marketing_authorisation": "authorised", "application_withdrawn": "withdrawn"}
_MAX_VALUES = 40  # per trial-measurement edge, so one busy endpoint cannot swell the file


@dataclass
class Graph:
    nodes: dict[str, dict] = field(default_factory=dict)   # id -> data
    edges: dict[str, dict] = field(default_factory=dict)   # id -> data
    title: str = ""
    built_at: str | None = None

    def node(self, nid: str, node_type: str, label: str, **detail) -> None:
        self.nodes.setdefault(nid, {"id": nid, "type": node_type, "label": label,
                                    "detail": {k: v for k, v in detail.items() if v not in (None, [], "")}})

    def edge(self, src: str, dst: str, rel: str, **data) -> dict:
        eid = f"{src}|{rel}|{dst}"
        return self.edges.setdefault(eid, {"id": eid, "source": src, "target": dst, "rel": rel, **data})

    def neighbours(self, nid: str, kind: str | None = None) -> set[str]:
        out = set()
        for e in self.edges.values():
            for a, b in ((e["source"], e["target"]), (e["target"], e["source"])):
                if a == nid and (kind is None or self.nodes.get(b, {}).get("type") == kind):
                    out.add(b)
        return out

    def keep(self, ids: set[str]) -> "Graph":
        g = Graph(title=self.title, built_at=self.built_at)
        g.nodes = {k: v for k, v in self.nodes.items() if k in ids}
        g.edges = {k: e for k, e in self.edges.items() if e["source"] in ids and e["target"] in ids}
        return g

    def elements(self) -> list[dict]:
        return ([{"group": "nodes", "data": n} for n in self.nodes.values()]
                + [{"group": "edges", "data": e} for e in self.edges.values()])


def full_graph(con, levels: tuple[str, ...] = ("primary",)) -> Graph:
    """Every node and edge in the database, with endpoints at `levels`."""
    g = Graph(built_at=query._built_at(con))
    for iid, label in con.execute("SELECT indication_id, label FROM graph.indication").fetchall():
        g.node(f"ind:{iid}", "indication", label)
    for pid, name, inn, cls, dev in con.execute(
            "SELECT product_id, name, inn, drug_class_id, development FROM graph.product").fetchall():
        g.node(f"prod:{pid}", "product", name, inn=inn, drug_class=cls, development=dev)
        g.nodes[f"prod:{pid}"]["development"] = bool(dev)  # drawn hollow: no label, no authorisation

    docs = defaultdict(list)
    for src, title, url in con.execute("""
            SELECT h.src_id, d.title, d.url FROM graph.edge h JOIN graph.document d ON d.doc_id = h.dst_id
            WHERE h.rel = 'HAS_DOCUMENT' AND h.src_type = 'decision' ORDER BY d.title""").fetchall():
        docs[src].append({"title": title, "url": url})
    for r in query._rows(con, """
            SELECT d.decision_id, d.agency, d.kind, d.submission, d.status, d.action_date, d.population,
                   a.number, a.product_id, ie.dst_id AS indication_id, ps.text AS indication_text
            FROM graph.decision d JOIN graph.application a USING (application_id)
            LEFT JOIN graph.edge ie ON ie.dst_type = 'indication' AND (
                 (ie.src_type = 'decision' AND ie.src_id = d.decision_id AND ie.rel = 'FOR_INDICATION')
              OR (d.kind = 'marketing_authorisation' AND ie.src_type = 'application'
                  AND ie.src_id = a.application_id AND ie.rel = 'INDICATED_FOR'))
            LEFT JOIN graph.passage ps ON ps.passage_id = ie.passage_id"""):
        nid = f"dec:{r['decision_id']}"
        g.node(nid, "decision", f"{r['agency']} {_DECISION_WORD.get(r['kind'], r['kind'])} {r['action_date'] or ''}".strip(),
               agency=r["agency"], kind=r["kind"], application=r["number"], submission=r["submission"],
               status=r["status"], date=r["action_date"], population=r["population"], documents=docs[r["decision_id"]])
        g.nodes[nid]["agency"] = r["agency"]
        g.nodes[nid]["withdrawn"] = r["kind"] == "application_withdrawn"
        g.edge(f"prod:{r['product_id']}", nid, "DECIDED")
        if r["indication_id"]:
            g.edge(nid, f"ind:{r['indication_id']}", "FOR_INDICATION", quote=r["indication_text"])

    cites = defaultdict(list)
    for tid, title, text in con.execute("""
            SELECT e.dst_id, d.title, ps.text FROM graph.edge e
            JOIN graph.document d ON d.doc_id = e.src_id JOIN graph.passage ps ON ps.passage_id = e.passage_id
            WHERE e.rel = 'CITES' ORDER BY d.title""").fetchall():
        cites[tid].append({"document": title, "quote": text})
    for r in query._rows(con, """
            SELECT t.*, e.src_id AS product_id FROM graph.trial t
            JOIN graph.edge e ON e.rel = 'TESTED_IN' AND e.dst_id = t.trial_id"""):
        nid = f"trial:{r['trial_id']}"
        g.node(nid, "trial", r["acronym"] or r["trial_id"], nct_id=r["trial_id"], title=r["title"],
               phases=r["phases"], enrollment=r["enrollment"], status=r["status"], sponsor=r["sponsor"],
               has_results=r["has_results"], cited_by=cites[r["trial_id"]][:6])
        g.edge(f"prod:{r['product_id']}", nid, "TESTED_IN")
    for tid, iid in con.execute("SELECT src_id, dst_id FROM graph.edge WHERE rel = 'STUDIES'").fetchall():
        g.edge(f"trial:{tid}", f"ind:{iid}", "STUDIES")

    labels = dict(con.execute("SELECT id, label FROM vocab.measurements").fetchall())
    eps = query._rows(con, f"""
        SELECT te.trial_endpoint_id, te.trial_id, te.level, te.registered_text, te.time_frame,
               ep.measurement_id, ep.form_id, ep.timepoint
        FROM graph.trial_endpoint te JOIN graph.endpoint ep USING (endpoint_id)
        WHERE ep.measurement_id IS NOT NULL AND te.level IN ({', '.join('?' for _ in levels)})
        ORDER BY te.trial_id, te.level, te.registered_text""", levels)
    values = defaultdict(list)
    for r in query._rows(con, f"""
            SELECT r.trial_endpoint_id, a.title AS arm, r.value_text, r.unit, r.n, r.source, ps.text AS quote
            FROM graph.result r JOIN graph.passage ps USING (passage_id) LEFT JOIN graph.arm a USING (arm_id)
            JOIN graph.trial_endpoint te USING (trial_endpoint_id)
            WHERE te.level IN ({', '.join('?' for _ in levels)}) AND coalesce(a.role, '') <> 'difference'
            ORDER BY CASE r.source WHEN 'ctgov' THEN 0 WHEN 'fda_label' THEN 1 WHEN 'ema_smpc' THEN 2 ELSE 3 END,
                     a.role DESC, a.title""",
            levels):
        values[r.pop("trial_endpoint_id")].append({k: v for k, v in r.items() if v is not None})
    for e in eps:
        mid = f"meas:{e['measurement_id']}"
        g.node(mid, "measurement", labels.get(e["measurement_id"], e["measurement_id"]), id=e["measurement_id"])
        tp = json.loads(e["timepoint"]) if e["timepoint"] else None
        edge = g.edge(f"trial:{e['trial_id']}", mid, "MEASURES", level="secondary", endpoints=[])
        if e["level"] == "primary":
            edge["level"] = "primary"
        edge["endpoints"].append({
            "level": e["level"], "text": e["registered_text"], "time_frame": e["time_frame"], "form": e["form_id"],
            "timepoint": f"{tp.get('unit')} {tp.get('value')}" if isinstance(tp, dict) and tp.get("value") else None,
            "values": values[e["trial_endpoint_id"]][:_MAX_VALUES]})

    for c in query._rows(con, """
            SELECT c.comment_id, c.product_id, c.agency, c.stance, c.point, c.quote, c.trial_id, c.measurement_id,
                   d.title AS document, d.url, ps.locator
            FROM graph.comment c JOIN graph.document d USING (doc_id) JOIN graph.passage ps USING (passage_id)"""):
        nid = f"cmt:{c['comment_id']}"
        g.node(nid, "comment", f"{c['agency']} {c['stance'].replace('_', ' ')}", agency=c["agency"],
               stance=c["stance"], point=c["point"] if c["point"] != c["quote"] else None, quote=c["quote"],
               document=c["document"], locator=c["locator"], url=c["url"], measurement=c["measurement_id"])
        g.nodes[nid]["stance"] = c["stance"]
        g.edge(nid, f"prod:{c['product_id']}", "ABOUT_PRODUCT")
        if c["measurement_id"] and f"meas:{c['measurement_id']}" in g.nodes:
            g.edge(nid, f"meas:{c['measurement_id']}", "ON_MEASUREMENT")
        if c["trial_id"]:
            g.edge(nid, f"trial:{c['trial_id']}", "ON_TRIAL")
    return g


def neighbourhood(con, focus: str | None = None, *, indication: str | None = None,
                  levels: tuple[str, ...] = ("primary",)) -> Graph:
    """The graph around a product, a trial or a measurement (or all of it),
    optionally in one indication."""
    g = full_graph(con, levels)
    keep = set(g.nodes)
    title = "Precedent graph"
    if focus and indication is None and _is_indication(con, g, focus):
        focus, indication = None, focus  # `designer graph copd`
    if focus:
        kind, seeds = _resolve_focus(con, g, focus)
        keep = set(seeds)
        products: set[str] = set()
        if kind == "product":
            products |= seeds
            trials = {t for p in seeds for t in g.neighbours(p, "trial")}
            keep |= trials | {m for t in trials for m in g.neighbours(t, "measurement")}
        elif kind == "trial":
            measurements = {m for t in seeds for m in g.neighbours(t, "measurement")}
            # The precedent: other trials on the same primary measurements.
            primary = {e["target"] for e in g.edges.values()
                       if e["source"] in seeds and e["rel"] == "MEASURES" and e["level"] == "primary"}
            others = {t for m in primary for t in g.neighbours(m, "trial")}
            keep |= measurements | others
            products |= {p for t in seeds | others for p in g.neighbours(t, "product")}
        else:  # measurement
            trials = {t for m in seeds for t in g.neighbours(m, "trial")}
            keep |= trials
            products |= {p for t in trials for p in g.neighbours(t, "product")}
        keep |= products
        studied = {i for t in keep if g.nodes[t]["type"] == "trial" for i in g.neighbours(t, "indication")}
        decisions = {d for p in products for d in g.neighbours(p, "decision")}
        if kind != "product":  # a product's whole record; otherwise its standing where these trials are
            decisions = {d for d in decisions if not g.neighbours(d, "indication") or g.neighbours(d, "indication") & studied}
        keep |= decisions | studied
        if kind == "product":
            keep |= {i for d in decisions for i in g.neighbours(d, "indication")}
        # Comments on a kept product, about a kept measurement or trial (or the programme).
        for c, n in g.nodes.items():
            if n["type"] != "comment":
                continue
            near = g.neighbours(c)
            if near & products and (kind == "product" or near & (keep - products)):
                keep.add(c)
        title = f"Precedent graph: {', '.join(g.nodes[s]['label'] for s in sorted(seeds))}"
        for s in seeds:
            g.nodes[s]["focus"] = True
    if indication:
        iid = f"ind:{query.resolve_indication(con, indication)}"
        trials = {t for t in keep if g.nodes[t]["type"] == "trial" and iid in g.neighbours(t, "indication")}
        decisions = {d for d in keep if g.nodes[d]["type"] == "decision" and iid in g.neighbours(d, "indication")}
        products = {p for p in keep if g.nodes[p]["type"] == "product" and g.neighbours(p, "trial") & trials}
        measurements = {m for m in keep if g.nodes[m]["type"] == "measurement" and g.neighbours(m, "trial") & trials}
        comments = set()
        for c in keep:
            if g.nodes[c]["type"] != "comment" or not g.neighbours(c, "product") & products:
                continue
            on = g.neighbours(c) - g.neighbours(c, "product")
            if not on or on & (measurements | trials):  # the programme, or something in this indication
                comments.add(c)
        keep = {iid} | trials | decisions | products | measurements | comments
        title += f" · {g.nodes[iid]['label']}"
    sub = g.keep(keep)
    # A measurement or comment left with nothing to connect to is noise.
    lonely = {n for n, d in sub.nodes.items() if d["type"] in ("measurement", "comment") and not sub.neighbours(n)}
    sub = sub.keep(set(sub.nodes) - lonely)
    sub.title = title
    return sub


def _is_indication(con, g: Graph, focus: str) -> bool:
    try:
        _resolve_focus(con, g, focus)
        return False  # a product, trial or measurement wins
    except query.NotFound:
        pass
    try:
        query.resolve_indication(con, focus)
        return True
    except query.NotFound:
        return False


def _resolve_focus(con, g: Graph, focus: str) -> tuple[str, set[str]]:
    f = focus.strip().lower()
    prods = {n for n, d in g.nodes.items() if d["type"] == "product"
             and f in (d["label"].lower(), (d["detail"].get("inn") or "").lower())}
    if prods:
        return "product", prods
    try:
        return "trial", {f"trial:{query.resolve_trial(con, focus)}"}
    except query.NotFound:
        pass
    try:
        ids = query.resolve_measurements(con, focus)
    except query.NotFound:
        ids = []
    seeds = {f"meas:{m}" for m in ids if f"meas:{m}" in g.nodes}
    if seeds:
        return "measurement", seeds
    raise query.NotFound(f"{focus!r} is not a product, trial, measurement or indication in this database")


def render_html(g: Graph) -> str:
    """One self-contained page: the template, Cytoscape.js and the graph's data."""
    assets = resources.files("endpoint_designer") / "assets"
    template = (assets / "graph.html").read_text(encoding="utf-8")
    cytoscape = (assets / "cytoscape.min.js").read_text(encoding="utf-8")
    data = json.dumps({"title": g.title, "built_at": g.built_at, "elements": g.elements()},
                      ensure_ascii=False, default=str)
    # Nothing in the data may close the <script> element it sits in.
    data = data.replace("</", "<\\/").replace("<!--", "<\\!--")
    return (template.replace("/*__CYTOSCAPE__*/", cytoscape.replace("</script", "<\\/script"))
            .replace("__DATA__", data)
            .replace("__TITLE__", _html_escape(g.title)))


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
