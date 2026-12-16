"""Read-only queries over the graph. These are what the CLI prints and what
the MCP server will expose, unchanged."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import duckdb


@dataclass
class Value:
    arm: str
    role: str | None
    value: str
    unit: str | None
    n: int | None
    source: str
    locator: str
    quote: str
    link_method: str | None


@dataclass
class EndpointPrecedent:
    trial_endpoint_id: str
    level: str
    registered_text: str
    time_frame: str | None
    conformed: dict
    values: list[Value] = field(default_factory=list)


@dataclass
class TrialTrace:
    nct_id: str
    acronym: str | None
    title: str
    phases: str | None
    enrollment: int | None
    has_results: bool
    label_citation: str | None
    endpoints: list[EndpointPrecedent] = field(default_factory=list)
    publications: list[dict] = field(default_factory=list)
    unplaced_label_values: list[Value] = field(default_factory=list)


@dataclass
class Trace:
    product: dict
    decisions: list[dict]
    indication_passages: list[dict]
    trials: list[TrialTrace]
    built_at: str | None


def connect(db_path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=True)


def _rows(con, sql, params=()):
    cur = con.execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def trace(con, inn: str, levels: tuple[str, ...] = ("primary",)) -> Trace:
    """Product -> applications and decisions -> label citations -> trials ->
    endpoints -> results from every source, with the quote behind each."""
    products = _rows(con, "SELECT * FROM graph.product WHERE lower(inn) = lower(?) OR lower(name) = lower(?)",
                     (inn, inn))
    if not products:
        raise KeyError(f"no product {inn!r} in this database")
    p = products[0]
    decisions = _rows(con, """
        SELECT a.agency, a.number, d.kind, d.submission, d.status, d.action_date, d.population,
               i.label AS indication, e.method AS indication_method
        FROM graph.application a
        JOIN graph.decision d USING (application_id)
        LEFT JOIN graph.edge e ON e.src_type = 'decision' AND e.src_id = d.decision_id AND e.rel = 'FOR_INDICATION'
        LEFT JOIN graph.indication i ON i.indication_id = e.dst_id
        WHERE a.product_id = ?
        ORDER BY d.action_date""", (p["product_id"],))
    ind_passages = _rows(con, """
        SELECT a.agency, a.number, ps.text, ps.locator, doc.url
        FROM graph.application a
        JOIN graph.edge e ON e.src_type = 'application' AND e.src_id = a.application_id AND e.rel = 'INDICATED_FOR'
        JOIN graph.passage ps ON ps.passage_id = e.passage_id
        JOIN graph.document doc ON doc.doc_id = ps.doc_id
        WHERE a.product_id = ?""", (p["product_id"],))

    cited = _rows(con, """
        SELECT e.dst_id AS nct_id, min(ps.text) AS sentence
        FROM graph.application a
        JOIN graph.edge h ON h.src_type = 'application' AND h.src_id = a.application_id AND h.rel = 'HAS_DOCUMENT'
        JOIN graph.edge e ON e.src_type = 'document' AND e.src_id = h.dst_id AND e.rel = 'CITES'
        JOIN graph.passage ps ON ps.passage_id = e.passage_id
        WHERE a.product_id = ?
        GROUP BY 1""", (p["product_id"],))
    trials = []
    for c in sorted(cited, key=lambda r: r["nct_id"]):
        t = _rows(con, "SELECT * FROM graph.trial WHERE trial_id = ?", (c["nct_id"],))
        if not t:
            continue
        t = t[0]
        tt = TrialTrace(t["trial_id"], t["acronym"], t["title"], t["phases"], t["enrollment"], t["has_results"],
                        c["sentence"])
        eps = _rows(con, f"""
            SELECT te.*, ep.conform_status, ep.measurement_id, ep.form_id, ep.reference_id, ep.direction_id,
                   ep.threshold_comparator, ep.threshold_value, ep.threshold_unit, ep.threshold_components,
                   ep.timepoint, ep.review_reason
            FROM graph.trial_endpoint te JOIN graph.endpoint ep USING (endpoint_id)
            WHERE te.trial_id = ? AND te.level IN ({', '.join('?' for _ in levels)})
            ORDER BY te.level, te.registered_text""", (t["trial_id"], *levels))
        for e in eps:
            ep = EndpointPrecedent(e["trial_endpoint_id"], e["level"], e["registered_text"], e["time_frame"], {
                k: e[k] for k in ("conform_status", "measurement_id", "form_id", "reference_id", "direction_id",
                                  "threshold_comparator", "threshold_value", "threshold_unit",
                                  "threshold_components", "timepoint",
                                  "review_reason") if e[k] is not None})
            if "threshold_components" in ep.conformed:
                ep.conformed["threshold_components"] = json.loads(ep.conformed["threshold_components"])
            ep.values = _values(con, "r.trial_endpoint_id = ?", (e["trial_endpoint_id"],))
            if ep.values or e["level"] == "primary":
                tt.endpoints.append(ep)
        tt.unplaced_label_values = _values(
            con, "r.trial_id = ? AND r.trial_endpoint_id IS NULL AND r.source = 'fda_label'", (t["trial_id"],))
        tt.publications = _rows(con, """
            SELECT pub.pmid, pub.title, pub.journal, pub.pub_date,
                   json_extract_string(e.attrs, '$.registry_reference_type') AS registry_type, e.method
            FROM graph.edge e JOIN graph.publication pub ON pub.pmid = e.src_id
            WHERE e.rel = 'ABOUT_TRIAL' AND e.dst_id = ?
            ORDER BY (registry_type = 'RESULT') DESC NULLS LAST, pub.pub_date""", (t["trial_id"],))
        trials.append(tt)
    built = con.execute("SELECT value FROM graph.meta WHERE key = 'built_at'").fetchone()
    return Trace(p, decisions, ind_passages, trials, built[0] if built else None)


def _values(con, where: str, params) -> list[Value]:
    rows = _rows(con, f"""
        SELECT a.title AS arm, a.role, r.value_text, r.unit, r.n, r.source, ps.locator, ps.text, r.link_method
        FROM graph.result r
        LEFT JOIN graph.arm a USING (arm_id)
        JOIN graph.passage ps ON ps.passage_id = r.passage_id
        WHERE {where}
        ORDER BY r.source, a.role DESC, a.title""", params)
    return [Value(r["arm"], r["role"], r["value_text"], r["unit"], r["n"], r["source"], r["locator"], r["text"],
                  r["link_method"]) for r in rows]


def as_json(obj) -> str:
    from dataclasses import asdict, is_dataclass

    return json.dumps(asdict(obj) if is_dataclass(obj) else obj, indent=2, default=str)


def crosscheck(con, tolerance: float = 0.5) -> list[dict]:
    """Every label value placed on a registered endpoint and arm, beside the
    registry's value for the same endpoint and arm. `agrees` is within
    `tolerance` (labels round to whole percentages)."""
    return _rows(con, """
        SELECT l.trial_id, t.acronym, te.level, l.row_label, a.title AS arm,
               l.value_text AS label_value, c.value_text AS registry_value,
               abs(l.value_num - c.value_num) <= ? AS agrees,
               pl.locator AS label_locator, pc.locator AS registry_locator
        FROM graph.result l
        JOIN graph.result c ON c.trial_endpoint_id = l.trial_endpoint_id AND c.arm_id = l.arm_id AND c.source = 'ctgov'
        JOIN graph.arm a ON a.arm_id = l.arm_id
        JOIN graph.trial t ON t.trial_id = l.trial_id
        JOIN graph.trial_endpoint te ON te.trial_endpoint_id = l.trial_endpoint_id
        JOIN graph.passage pl ON pl.passage_id = l.passage_id
        JOIN graph.passage pc ON pc.passage_id = c.passage_id
        WHERE l.source = 'fda_label'
        ORDER BY agrees, l.trial_id, te.level, l.row_label, a.title""", (tolerance,))
