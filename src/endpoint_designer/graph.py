"""The precedent graph as a picture: one self-contained HTML file (Cytoscape.js
inlined) that opens in a browser with no network and no server.

Nodes are indications, products, regulatory decisions, trials, measurements
(the conformed endpoint concept, shared across trials, which is what makes it
a network) and regulator comments. Clicking a node or an edge shows what the
database holds for it, with the quote behind each number.
"""
from __future__ import annotations

import base64
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from . import query

_DECISION_WORD = {"approval": "approval", "efficacy_supplement": "supplement",
                  "marketing_authorisation": "authorised", "application_withdrawn": "withdrawn",
                  "accelerated_approval": "accelerated approval", "conversion_to_full": "converted to full",
                  "accelerated_approval_withdrawn": "accelerated approval withdrawn",
                  "conditional_ma": "conditionally authorised"}
_MAX_VALUES = 40  # per trial-measurement endpoint, so one busy endpoint cannot swell the file
_MAX_PUBLICATIONS = 12  # per trial; the count says how many more there are


def _facet_word(value: str) -> str:
    """A setting the knowledge base has no term for, as a label: stage_iii -> Stage III."""
    words = [w.upper() if re.fullmatch(r"[ivx]+", w) else w for w in value.split("_")]
    return " ".join([words[0][:1].upper() + words[0][1:], *words[1:]])


@dataclass
class Graph:
    nodes: dict[str, dict] = field(default_factory=dict)   # id -> data
    edges: dict[str, dict] = field(default_factory=dict)   # id -> data
    passages: dict[str, list] = field(default_factory=dict)  # passage_id -> [text, locator, doc_id]
    documents: dict[str, dict] = field(default_factory=dict)  # doc_id -> title, url, kind
    facet_names: dict[str, str] = field(default_factory=dict)  # "biomarker:kras_g12c" -> "KRAS G12C"
    title: str = ""
    built_at: str | None = None

    def node(self, nid: str, node_type: str, label: str, **detail) -> None:
        self.nodes.setdefault(nid, {"id": nid, "type": node_type, "label": label,
                                    "detail": {k: v for k, v in detail.items() if v not in (None, [], "")}})

    def edge(self, src: str, dst: str, rel: str, **data) -> dict:
        eid = f"{src}|{rel}|{dst}"
        return self.edges.setdefault(eid, {"id": eid, "source": src, "target": dst, "rel": rel, **data})

    def passage(self, pid: str | None) -> str | None:
        """Note that a quote is used; its text is loaded once, by `load_passages`."""
        if pid:
            self.passages.setdefault(pid, [])
        return pid

    def load_passages(self, con) -> None:
        ids = list(self.passages)
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            for pid, text, locator, doc_id, title, url, dkind in con.execute(f"""
                    SELECT ps.passage_id, ps.text, ps.locator, d.doc_id, d.title, d.url, d.kind
                    FROM graph.passage ps JOIN graph.document d USING (doc_id)
                    WHERE ps.passage_id IN ({', '.join('?' for _ in chunk)})""", chunk).fetchall():
                self.passages[pid] = [text, locator, doc_id]
                self.documents[doc_id] = {"title": title, "url": url or None, "kind": dkind}

    def neighbours(self, nid: str, kind: str | None = None) -> set[str]:
        out = set()
        for e in self.edges.values():
            for a, b in ((e["source"], e["target"]), (e["target"], e["source"])):
                if a == nid and (kind is None or self.nodes.get(b, {}).get("type") == kind):
                    out.add(b)
        return out

    def keep(self, ids: set[str]) -> "Graph":
        g = Graph(title=self.title, built_at=self.built_at, facet_names=self.facet_names)
        g.nodes = {k: v for k, v in self.nodes.items() if k in ids}
        g.edges = {k: e for k, e in self.edges.items() if e["source"] in ids and e["target"] in ids}
        used = set(_pids([g.nodes, g.edges]))
        g.passages = {k: v for k, v in self.passages.items() if k in used}
        g.documents = {d: self.documents[d] for d in {p[2] for p in g.passages.values() if p}}
        return g

    def facet_labels(self) -> list[dict]:
        """The oncology facets on the trials drawn, for the atlas's filter:
        [{"id": "biomarker:kras_g12c", "facet": "biomarker", "label": "KRAS G12C"}]."""
        used = sorted({f for n in self.nodes.values() if n["type"] == "trial" for f in n["detail"].get("facets", [])})
        order = {"biomarker": 0, "line": 1, "setting": 2}
        return [{"id": f, "facet": f.split(":", 1)[0], "label": self.facet_names.get(f, _facet_word(f.split(":", 1)[1]))}
                for f in sorted(used, key=lambda f: (order.get(f.split(":", 1)[0], 9), f))]

    def elements(self) -> list[dict]:
        return ([{"group": "nodes", "data": n} for n in self.nodes.values()]
                + [{"group": "edges", "data": e} for e in self.edges.values()])


def full_graph(con, levels: tuple[str, ...] = ("primary", "secondary")) -> Graph:
    """Every node and edge in the database, with endpoints at `levels`.

    Quotes are not repeated on every number: each piece of evidence names its
    passage id, and `Graph.passages` holds every quoted passage once."""
    g = Graph(built_at=query._built_at(con))
    pv = g.passage  # register a passage, get its id back
    for iid, label in con.execute("SELECT indication_id, label FROM graph.indication WHERE parent_id IS NULL").fetchall():
        g.node(f"ind:{iid}", "indication", label)
    for pid, name, inn, cls, dev in con.execute(
            "SELECT product_id, name, inn, drug_class_id, development FROM graph.product").fetchall():
        g.node(f"prod:{pid}", "product", name, inn=inn, drug_class=cls, development=dev)
        g.nodes[f"prod:{pid}"]["development"] = bool(dev)  # drawn hollow: no label, no authorisation

    docs = defaultdict(list)
    for src, title, url, kind in con.execute("""
            SELECT h.src_id, d.title, d.url, d.kind FROM graph.edge h JOIN graph.document d ON d.doc_id = h.dst_id
            WHERE h.rel = 'HAS_DOCUMENT' AND h.src_type = 'decision' ORDER BY d.title""").fetchall():
        docs[src].append({"title": title, "url": url, "kind": kind})
    # An accelerated approval FDA withdrew no longer stands, like an EMA
    # application withdrawn.
    ended = {r[0] for r in con.execute("SELECT dst_id FROM graph.edge WHERE rel = 'WITHDRAWS'").fetchall()}
    for r in query._rows(con, """
            SELECT d.decision_id, d.agency, d.kind, d.submission, d.status, d.action_date, d.population,
                   a.number, a.holder, a.product_id, ie.dst_id AS indication_id, ie.passage_id
            FROM graph.decision d JOIN graph.application a USING (application_id)
            LEFT JOIN graph.edge ie ON ie.dst_type = 'indication' AND (
                 (ie.src_type = 'decision' AND ie.src_id = d.decision_id AND ie.rel = 'FOR_INDICATION')
              OR (d.kind IN ('marketing_authorisation', 'conditional_ma') AND ie.src_type = 'application'
                  AND ie.src_id = a.application_id AND ie.rel = 'INDICATED_FOR'))"""):
        nid = f"dec:{r['decision_id']}"
        g.node(nid, "decision", f"{r['agency']} {_DECISION_WORD.get(r['kind'], r['kind'])} {r['action_date'] or ''}".strip(),
               agency=r["agency"], kind=r["kind"], application=r["number"], holder=r["holder"],
               submission=r["submission"], status=r["status"], date=r["action_date"], population=r["population"],
               documents=docs[r["decision_id"]])
        g.nodes[nid]["agency"] = r["agency"]
        g.nodes[nid]["withdrawn"] = (r["kind"] in ("application_withdrawn", "accelerated_approval_withdrawn")
                                     or r["decision_id"] in ended)
        g.edge(f"prod:{r['product_id']}", nid, "DECIDED")
        if r["indication_id"]:
            g.edge(nid, f"ind:{r['indication_id']}", "FOR_INDICATION", pid=pv(r["passage_id"]))

    cites = defaultdict(list)
    for tid, title, kind, pid in con.execute("""
            SELECT e.dst_id, d.title, d.kind, e.passage_id FROM graph.edge e
            JOIN graph.document d ON d.doc_id = e.src_id
            WHERE e.rel = 'CITES' ORDER BY d.title""").fetchall():
        cites[tid].append({"document": title, "kind": kind, "pid": pv(pid)})
    pubs = defaultdict(list)
    for r in query._rows(con, """
            SELECT e.dst_id AS trial_id, p.pmid, p.title, p.journal, p.pub_date,
                   coalesce(json_extract_string(e.attrs, '$.registry_reference_type'), '') AS ref
            FROM graph.edge e JOIN graph.publication p ON p.pmid = e.src_id
            WHERE e.rel = 'ABOUT_TRIAL' ORDER BY p.pub_date DESC NULLS LAST"""):
        pubs[r.pop("trial_id")].append(r)
    arms = defaultdict(list)
    for tid, title, role in con.execute(
            "SELECT trial_id, title, role FROM graph.arm WHERE coalesce(role, '') <> 'difference' "
            "ORDER BY trial_id, role DESC, title").fetchall():
        arms[tid].append({"title": title, "role": role})
    # Oncology: a trial's biomarker, line and setting, for the atlas's filter.
    trial_facets = defaultdict(list)
    has_facets = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'graph' "
                             "AND table_name = 'trial_facet'").fetchone()[0]
    for tid, facet, value in (con.execute("SELECT trial_id, facet, value FROM graph.trial_facet "
                                          "ORDER BY 1, 2, 3").fetchall() if has_facets else []):
        trial_facets[tid].append(f"{facet}:{value}")
    if has_facets:
        for table, facet in (("biomarkers", "biomarker"), ("treatment_settings", None)):
            for tid, label, kind in con.execute(
                    f"SELECT id, label, {'kind' if facet is None else 'NULL'} FROM vocab.{table}").fetchall():
                f = facet or ("line" if kind == "line_of_therapy" else "setting")
                g.facet_names[f"{f}:{tid}"] = label
    for r in query._rows(con, """
            SELECT t.*, e.src_id AS product_id FROM graph.trial t
            JOIN graph.edge e ON e.rel = 'TESTED_IN' AND e.dst_id = t.trial_id"""):
        nid = f"trial:{r['trial_id']}"
        g.node(nid, "trial", r["acronym"] or r["trial_id"], nct_id=r["trial_id"], title=r["title"],
               facets=trial_facets.get(r["trial_id"]) or None,
               phases=r["phases"], enrollment=r["enrollment"], status=r["status"], sponsor=r["sponsor"],
               start=r["start_date"], completion=r["completion_date"], has_results=r["has_results"],
               arms=arms[r["trial_id"]], cited_by=cites[r["trial_id"]][:8],
               publications=pubs[r["trial_id"]][:_MAX_PUBLICATIONS], publication_count=len(pubs[r["trial_id"]]))
        g.nodes[nid]["cited"] = bool(cites[r["trial_id"]])  # named in a label or SmPC: drawn with a ring
        g.edge(f"prod:{r['product_id']}", nid, "TESTED_IN")
    for tid, iid in con.execute("SELECT src_id, dst_id FROM graph.edge WHERE rel = 'STUDIES'").fetchall():
        g.edge(f"trial:{tid}", f"ind:{iid}", "STUDIES")

    vocab = {r["id"]: r for r in query._rows(con, """
        SELECT id, label, definition, domain, method, default_direction, mcid FROM vocab.measurements""")}
    marks = ", ".join("?" for _ in levels)
    eps = query._rows(con, f"""
        SELECT te.trial_endpoint_id, te.trial_id, te.level, te.registered_text, te.time_frame, te.passage_id,
               ep.measurement_id, ep.form_id, ep.timepoint
        FROM graph.trial_endpoint te JOIN graph.endpoint ep USING (endpoint_id)
        WHERE ep.measurement_id IS NOT NULL AND te.level IN ({marks})
        ORDER BY te.trial_id, te.level, te.registered_text""", levels)
    values = defaultdict(list)
    for r in query._rows(con, f"""
            SELECT r.trial_endpoint_id, a.title AS arm, a.role, r.value_text AS v, r.value_num AS x, r.unit,
                   r.n, r.lower AS lo, r.upper AS hi, r.statistic AS stat, r.source AS src, r.passage_id AS pid
            FROM graph.result r LEFT JOIN graph.arm a USING (arm_id)
            JOIN graph.trial_endpoint te USING (trial_endpoint_id)
            WHERE te.level IN ({marks}) AND coalesce(a.role, '') <> 'difference'
            ORDER BY CASE r.source WHEN 'fda_label' THEN 0 WHEN 'ema_smpc' THEN 1 WHEN 'ctgov' THEN 2 ELSE 3 END,
                     a.role DESC, a.title""",
            levels):
        r["pid"] = pv(r["pid"])
        values[r.pop("trial_endpoint_id")].append({k: v for k, v in r.items() if v is not None})
    for e in eps:
        mid = f"meas:{e['measurement_id']}"
        m = vocab.get(e["measurement_id"], {})
        g.node(mid, "measurement", m.get("label") or e["measurement_id"], id=e["measurement_id"],
               definition=m.get("definition"), domain=m.get("domain"), method=m.get("method"),
               direction=m.get("default_direction"), mcid=m.get("mcid"))
        tp = json.loads(e["timepoint"]) if e["timepoint"] else None
        edge = g.edge(f"trial:{e['trial_id']}", mid, "MEASURES", level="secondary", endpoints=[], sources=[])
        if e["level"] == "primary":
            edge["level"] = "primary"
        vals = values[e["trial_endpoint_id"]][:_MAX_VALUES]
        edge["sources"] = sorted(set(edge["sources"]) | {v["src"] for v in vals})
        edge["endpoints"].append({
            "level": e["level"], "text": e["registered_text"], "time_frame": e["time_frame"], "form": e["form_id"],
            "pid": pv(e["passage_id"]),
            "timepoint": f"{tp.get('unit')} {tp.get('value')}" if isinstance(tp, dict) and tp.get("value") else None,
            "values": vals})
    for edge in g.edges.values():
        if edge["rel"] == "MEASURES":
            # The strongest evidence behind the line: a label or SmPC number, else
            # the registry's, else only a journal abstract (pre-regulatory).
            s = set(edge["sources"])
            edge["grade"] = ("label" if s & {"fda_label", "ema_smpc"} else "registry" if "ctgov" in s
                             else "publication" if "publication" in s else "none")
            edge["endpoints"].sort(key=lambda ep: ep["level"] != "primary")

    # Journal abstracts that a number in the graph was read from.
    for r in query._rows(con, """
            SELECT DISTINCT d.doc_id, d.title, d.url, r.trial_id, p.pmid, p.journal, p.pub_date
            FROM graph.result r JOIN graph.passage ps USING (passage_id) JOIN graph.document d USING (doc_id)
            LEFT JOIN graph.publication p ON p.doc_id = d.doc_id
                 OR p.pmid = regexp_extract(d.url, 'pubmed.ncbi.nlm.nih.gov/([0-9]+)', 1)
            WHERE r.source = 'publication' AND r.trial_id IS NOT NULL"""):
        nid = f"pub:{r['doc_id']}"
        year = (r["pub_date"] or "")[:4]
        g.node(nid, "publication", " ".join(x for x in (r["journal"], year) if x) or "abstract",
               title=r["title"], url=r["url"], pmid=r["pmid"], journal=r["journal"], date=r["pub_date"])
        g.edge(nid, f"trial:{r['trial_id']}", "REPORTS")

    for c in query._rows(con, """
            SELECT c.comment_id, c.product_id, c.agency, c.stance, c.point, c.quote, c.trial_id, c.measurement_id,
                   c.method, c.passage_id, d.title AS document, d.url, ps.locator
            FROM graph.comment c JOIN graph.document d USING (doc_id) JOIN graph.passage ps USING (passage_id)"""):
        nid = f"cmt:{c['comment_id']}"
        g.node(nid, "comment", f"{c['agency']} {c['stance'].replace('_', ' ')}", agency=c["agency"],
               stance=c["stance"], point=c["point"] if c["point"] != c["quote"] else None, quote=c["quote"],
               document=c["document"], locator=c["locator"], url=c["url"], measurement=c["measurement_id"],
               method=c["method"], pid=pv(c["passage_id"]))
        g.nodes[nid]["stance"] = c["stance"]
        g.nodes[nid]["agency"] = c["agency"]
        g.edge(nid, f"prod:{c['product_id']}", "ABOUT_PRODUCT")
        if c["measurement_id"] and f"meas:{c['measurement_id']}" in g.nodes:
            g.edge(nid, f"meas:{c['measurement_id']}", "ON_MEASUREMENT")
        if c["trial_id"] and f"trial:{c['trial_id']}" in g.nodes:
            g.edge(nid, f"trial:{c['trial_id']}", "ON_TRIAL")
    g.load_passages(con)
    _tag_indications(g)
    return g


def _tag_indications(g: Graph) -> None:
    """Which indications each node belongs to, so the page can show one at a time."""
    def of(nid: str) -> set[str]:
        n = g.nodes[nid]
        t = n["type"]
        if t == "indication":
            return {nid}
        if t == "trial":
            return g.neighbours(nid, "indication")
        if t == "decision":
            own = g.neighbours(nid, "indication")
            return own or {i for p in g.neighbours(nid, "product") for i in of(p)}
        if t == "product":
            return ({i for tr in g.neighbours(nid, "trial") for i in g.neighbours(tr, "indication")}
                    | {i for d in g.neighbours(nid, "decision") for i in g.neighbours(d, "indication")})
        if t in ("measurement", "publication"):
            return {i for tr in g.neighbours(nid, "trial") for i in g.neighbours(tr, "indication")}
        if t == "comment":
            on = {i for tr in g.neighbours(nid, "trial") for i in g.neighbours(tr, "indication")}
            prod = {i for p in g.neighbours(nid, "product") for i in of(p)}
            meas = {i for m in g.neighbours(nid, "measurement") for i in of(m)}
            return on or (prod & meas if meas else prod) or prod
        return set()
    adjacency: dict[str, set[str]] = defaultdict(set)
    for e in g.edges.values():
        adjacency[e["source"]].add(e["target"])
        adjacency[e["target"]].add(e["source"])
    g.neighbours = lambda nid, kind=None: {b for b in adjacency[nid]  # type: ignore[method-assign]
                                           if kind is None or g.nodes.get(b, {}).get("type") == kind}
    try:
        for nid, n in g.nodes.items():
            n["ind"] = sorted(of(nid))
    finally:
        del g.neighbours


def _pids(obj):
    """Every passage id named anywhere in nodes and edges."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "pid" and isinstance(v, str):
                yield v
            else:
                yield from _pids(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _pids(v)


def neighbourhood(con, focus: str | None = None, *, indication: str | None = None,
                  levels: tuple[str, ...] = ("primary", "secondary")) -> Graph:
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
        keep |= {p for p, n in g.nodes.items() if n["type"] == "publication" and g.neighbours(p, "trial") & keep}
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
        publications = {p for p in keep if g.nodes[p]["type"] == "publication" and g.neighbours(p, "trial") & trials}
        keep = {iid} | trials | decisions | products | measurements | comments | publications
        title += f" · {g.nodes[iid]['label']}"
    sub = g.keep(keep)
    # A measurement or comment left with nothing to connect to is noise.
    lonely = {n for n, d in sub.nodes.items() if d["type"] in ("measurement", "comment") and not sub.neighbours(n)}
    sub = sub.keep(set(sub.nodes) - lonely)
    sub.title = title
    return sub


def _is_indication(con, g: Graph, focus: str) -> bool:
    try:
        _resolve_focus(con, g, focus, measurements=False)
        return False  # a product or trial wins
    except query.NotFound:
        pass
    try:  # then an indication: "copd" is the indication, not the COPD Assessment Test
        query.resolve_indication(con, focus)
        return True
    except query.NotFound:
        return False


def _resolve_focus(con, g: Graph, focus: str, measurements: bool = True) -> tuple[str, set[str]]:
    f = focus.strip().lower()
    prods = {n for n, d in g.nodes.items() if d["type"] == "product"
             and f in (d["label"].lower(), (d["detail"].get("inn") or "").lower())}
    if prods:
        return "product", prods
    try:
        return "trial", {f"trial:{query.resolve_trial(con, focus)}"}
    except query.NotFound:
        if not measurements:
            raise
    try:
        ids = query.resolve_measurements(con, focus)
    except query.NotFound:
        ids = []
    seeds = {f"meas:{m}" for m in ids if f"meas:{m}" in g.nodes}
    if seeds:
        return "measurement", seeds
    raise query.NotFound(f"{focus!r} is not a product, trial, measurement or indication in this database")


def page_data(g: Graph, secondary: bool = False) -> str:
    """What the page draws, as JSON."""
    return json.dumps({"title": g.title, "built_at": g.built_at, "secondary": secondary,
                       "elements": g.elements(), "passages": g.passages, "documents": g.documents,
                       "facets": g.facet_labels()},
                      ensure_ascii=False, default=str, separators=(",", ":"))


def _page(title: str, start: str) -> str:
    """The template with Cytoscape.js and the fonts inlined, and the script that starts it."""
    assets = resources.files("endpoint_designer") / "assets"
    out = (assets / "graph.html").read_text(encoding="utf-8")
    cytoscape = (assets / "cytoscape.min.js").read_text(encoding="utf-8")
    out = out.replace("/*__CYTOSCAPE__*/", cytoscape.replace("</script", "<\\/script"))
    for name in ("instrument-serif", "geist", "geist-mono"):
        b64 = base64.b64encode((assets / "fonts" / f"{name}.woff2").read_bytes()).decode("ascii")
        out = out.replace(f"__FONT_{name.upper().replace('-', '_')}__", b64)
    return out.replace("__TITLE__", _html_escape(title)).replace("/*__START__*/", start)


def render_app_html() -> str:
    """The same page without data, for a chat (`show_graph` in `graph_app.py`): it asks the host for its graph.

    A host's content policy blocks fonts loaded from a URL, data: ones too, so here the script gets them as bytes."""
    bridge = (resources.files("endpoint_designer") / "assets" / "graph-app.js").read_text(encoding="utf-8")
    page = _page("Precedent atlas", "\n" + bridge)
    faces = re.findall(r'@font-face \{ font-family: "([^"]+)";.*?font-weight: ([\d ]+);.*?base64,([^)]+)\).*?\}\n', page, re.S)
    page = re.sub(r"@font-face \{.*?\}\n", "", page, flags=re.S)
    return page.replace("/*__FONTS__*/ []", json.dumps(faces))


def render_html(g: Graph, *, secondary: bool = False, source: dict | None = None) -> str:
    """One self-contained page: the template, Cytoscape.js, the fonts and the
    graph's data. It opens from disk with no network and no server.

    `secondary` only sets whether secondary endpoints are drawn when the page
    opens; they are in the file either way, behind a switch. `source`, when
    given, is written into the page (a <meta>), so that a later build can
    draw it again the same way (`refresh_atlases`)."""
    # Nothing in the data may close the <script> element it sits in.
    data = page_data(g, secondary).replace("</", "<\\/").replace("<!--", "<\\!--")
    out = _page(g.title, f"\nconst DATA = {data};\nstartAtlas(DATA);\n")
    if source is not None:
        meta = f'<meta name="{SOURCE_META}" content="{_html_escape(json.dumps(source, sort_keys=True))}">'
        out = out.replace("</head>", meta + "\n</head>", 1)
    return out


# ── keeping atlases in step with the database ────────────────────────────

SOURCE_META = "designer-graph"


def atlas_name(focus: str | None, indication: str | None) -> Path:
    slug = "-".join(x for x in (focus, indication) if x) or "all"
    return Path(f"graph-{''.join(ch if ch.isalnum() else '-' for ch in slug.lower()).strip('-')}.html")


def write_atlas(con, db: Path, out: Path | None = None, focus: str | None = None, indication: str | None = None,
                secondary: bool = False) -> tuple[Path, Graph]:
    """Draw the atlas (all of it, or around `focus` / in `indication`) into
    `out` (default graph-<focus>.html), recording how, for `refresh_atlases`.
    Raises query.NotFound for a focus that isn't in the database."""
    g = neighbourhood(con, focus, indication=indication)
    out = out or atlas_name(focus, indication)
    source = {"db": str(Path(db).resolve()), "focus": focus, "indication": indication, "secondary": secondary}
    out.write_text(render_html(g, secondary=secondary, source=source), encoding="utf-8")
    return out, g


def atlas_source(path: Path) -> dict | None:
    """How an atlas file was drawn, from its <meta>; None for a page drawn
    before atlases recorded it (or not an atlas)."""
    with path.open(encoding="utf-8", errors="replace") as f:
        head = f.read(200_000)  # the <head> holds the template's styles, then the meta
    m = re.search(rf'<meta name="{SOURCE_META}" content="([^"]*)">', head)
    if not m:
        return None
    raw = m.group(1).replace("&quot;", '"').replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    try:
        return json.loads(raw)
    except ValueError:
        return None


def refresh_atlases(db: Path, folder: Path = Path("."), log=lambda _m: None) -> list[Path]:
    """After a build: draw again every atlas in `folder` that was drawn from
    `db`, the same way, so the pages match the database. graph-all.html from
    before atlases recorded how is the whole graph, so it is drawn again too;
    another such page is named in the log, to be drawn once more by hand.
    With no atlas there yet, draws graph-all.html. Returns the pages written."""
    db = Path(db).resolve()
    jobs: list[tuple[Path, dict]] = []
    for path in sorted(Path(folder).glob("graph-*.html")):
        src = atlas_source(path)
        if src is None:
            if path.name == "graph-all.html":
                jobs.append((path, {"focus": None, "indication": None, "secondary": False}))
            else:
                log(f"{path.name} was drawn before atlases recorded how: run `designer graph` for it once more, "
                    "and later builds will keep it up to date")
            continue
        if Path(src.get("db") or "").resolve() == db:
            jobs.append((path, src))
    if not any(Path(folder).glob("graph-*.html")):
        jobs.append((Path(folder) / "graph-all.html", {"focus": None, "indication": None, "secondary": False}))
    if not jobs:
        return []
    con = query.connect(db)
    written = []
    for path, src in jobs:
        try:
            write_atlas(con, db, path, src.get("focus"), src.get("indication"), bool(src.get("secondary")))
        except query.NotFound as exc:
            log(f"{path.name}: not drawn again, {exc}")
            continue
        written.append(path)
    con.close()
    return written


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
