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
class CommentRow:
    product: str
    agency: str
    document: str
    url: str | None
    locator: str
    stance: str
    point: str
    quote: str
    trial: str | None  # acronym or NCT id
    measurement_id: str | None
    method: str
    model: str


@dataclass
class Trace:
    product: dict
    decisions: list[dict]
    indication_passages: list[dict]
    trials: list[TrialTrace]
    built_at: str | None
    comments: list[CommentRow] = field(default_factory=list)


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

    # Every trial of the product, with the label's citation sentence where one exists.
    cited = _rows(con, """
        WITH label_cites AS (
            SELECT e.dst_id AS nct_id, min(ps.text) AS sentence
            FROM graph.application a
            JOIN graph.edge h ON h.src_type = 'application' AND h.src_id = a.application_id
                             AND h.rel = 'HAS_DOCUMENT'
            JOIN graph.edge e ON e.src_type = 'document' AND e.src_id = h.dst_id AND e.rel = 'CITES'
            JOIN graph.passage ps ON ps.passage_id = e.passage_id
            WHERE a.product_id = ?
            GROUP BY 1)
        SELECT t.dst_id AS nct_id, lc.sentence
        FROM graph.edge t LEFT JOIN label_cites lc ON lc.nct_id = t.dst_id
        WHERE t.src_type = 'product' AND t.src_id = ? AND t.rel = 'TESTED_IN'""",
        (p["product_id"], p["product_id"]))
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
            con, "r.trial_id = ? AND r.trial_endpoint_id IS NULL AND r.source IN ('fda_label', 'ema_smpc')", (t["trial_id"],))
        tt.publications = _rows(con, """
            SELECT pub.pmid, pub.title, pub.journal, pub.pub_date,
                   json_extract_string(e.attrs, '$.registry_reference_type') AS registry_type, e.method
            FROM graph.edge e JOIN graph.publication pub ON pub.pmid = e.src_id
            WHERE e.rel = 'ABOUT_TRIAL' AND e.dst_id = ?
            ORDER BY (registry_type = 'RESULT') DESC NULLS LAST, pub.pub_date""", (t["trial_id"],))
        trials.append(tt)
    built = con.execute("SELECT value FROM graph.meta WHERE key = 'built_at'").fetchone()
    return Trace(p, decisions, ind_passages, trials, built[0] if built else None,
                 comments(con, product=p["inn"]))


@dataclass
class PrecedentRow:
    product: str
    inn: str
    drug_class_id: str | None
    fda: str | None  # "approved 2017-03-28" or None: the indication's FDA actions
    ema: str | None
    nct_id: str
    acronym: str | None
    phases: str | None
    level: str
    registered_text: str
    measurement_id: str | None
    form_id: str | None
    direction_id: str | None
    threshold_components: list[dict]
    timepoint: str | None
    values: list[Value] = field(default_factory=list)
    indication: str | None = None  # label of the indication the trial studies


@dataclass
class Precedent:
    query: str
    measurements: list[str]
    rows: list[PrecedentRow]
    built_at: str | None
    comments: list[CommentRow] = field(default_factory=list)  # regulators on these measurements


def resolve_measurements(con, text: str, same_concept: bool = True) -> list[str]:
    """Measurement ids for what a person typed: an id ("easi"), a synonym
    ("IGA", "PP-NRS", "EASI-75") or a word of the label. With `same_concept`,
    every measurement under the same concept comes along, so "IGA" also finds
    vIGA-AD."""
    t = text.strip().lower()
    ids = [r[0] for r in con.execute("SELECT id FROM vocab.measurements WHERE lower(id) = ?", (t,)).fetchall()]
    if not ids:
        ids = [r[0] for r in con.execute("""
            SELECT DISTINCT term_id FROM vocab.synonyms
            WHERE dimension = 'measurement' AND lower(synonym) = ?""", (t,)).fetchall()]
    if not ids:
        ids = [r[0] for r in con.execute(
            "SELECT id FROM vocab.measurements WHERE contains(lower(label), ?) ORDER BY id", (t,)).fetchall()]
    if not ids:
        raise KeyError(f"no measurement matches {text!r}")
    if same_concept:
        ids = [r[0] for r in con.execute("""
            SELECT id FROM vocab.measurements
            WHERE concept IN (SELECT concept FROM vocab.measurements WHERE id IN (SELECT unnest(?)))
            ORDER BY id""", (ids,)).fetchall()]
    return ids


def resolve_indication(con, text: str) -> str:
    """An indication id for what a person typed: an id ("copd") or a word of
    its label ("atopic", "obstructive")."""
    t = text.strip().lower()
    rows = con.execute("""
        SELECT indication_id FROM graph.indication
        WHERE lower(indication_id) = ? OR contains(lower(label), ?)
        ORDER BY lower(indication_id) = ? DESC, indication_id""", (t, t, t)).fetchall()
    if not rows:
        known = ", ".join(r[0] for r in con.execute("SELECT indication_id FROM graph.indication ORDER BY 1").fetchall())
        raise KeyError(f"no indication matches {text!r}; this database has: {known}")
    return rows[0][0]


def precedent(con, measurement: str, *, levels: tuple[str, ...] = ("primary", "secondary"),
              form: str | None = None, week: str | None = None, same_concept: bool = True,
              indication: str | None = None) -> Precedent:
    """Every registered endpoint on a measurement, across products: the
    product's regulatory standing for the indication, the trial, the
    conformed endpoint and the numbers from each source."""
    ids = resolve_measurements(con, measurement, same_concept)
    ind = resolve_indication(con, indication) if indication else None
    # A product's standing is per indication: an FDA approval or supplement,
    # or an EMA withdrawal, names its indication; an EMA authorisation counts
    # where the authorised indication text names it.
    rows = _rows(con, f"""
        WITH status AS (
            SELECT a.product_id, a.agency, ie.dst_id AS indication_id,
                   string_agg(d.kind || ' ' || coalesce(d.action_date, '?'), '; ' ORDER BY d.action_date) AS actions
            FROM graph.application a JOIN graph.decision d USING (application_id)
            JOIN graph.edge ie ON ie.dst_type = 'indication' AND (
                 (ie.src_type = 'decision' AND ie.src_id = d.decision_id AND ie.rel = 'FOR_INDICATION')
              OR (d.kind = 'marketing_authorisation' AND ie.src_type = 'application'
                  AND ie.src_id = a.application_id AND ie.rel = 'INDICATED_FOR'))
            GROUP BY 1, 2, 3)
        SELECT p.name AS product, p.inn, p.drug_class_id, i.indication_id, i.label AS indication,
               fda.actions AS fda, ema.actions AS ema,
               t.trial_id, t.acronym, t.phases, te.trial_endpoint_id, te.level, te.registered_text,
               ep.measurement_id, ep.form_id, ep.direction_id, ep.threshold_components, ep.timepoint
        FROM graph.edge tested
        JOIN graph.product p ON p.product_id = tested.src_id
        JOIN graph.trial t ON t.trial_id = tested.dst_id
        JOIN graph.edge studies ON studies.src_type = 'trial' AND studies.src_id = t.trial_id
                               AND studies.rel = 'STUDIES'
        JOIN graph.indication i ON i.indication_id = studies.dst_id
        JOIN graph.trial_endpoint te ON te.trial_id = t.trial_id
        JOIN graph.endpoint ep USING (endpoint_id)
        LEFT JOIN status fda ON fda.product_id = p.product_id AND fda.agency = 'FDA'
                            AND fda.indication_id = i.indication_id
        LEFT JOIN status ema ON ema.product_id = p.product_id AND ema.agency = 'EMA'
                            AND ema.indication_id = i.indication_id
        WHERE tested.rel = 'TESTED_IN' AND ep.measurement_id IN (SELECT unnest(?))
          AND te.level IN ({', '.join('?' for _ in levels)})
          AND (? IS NULL OR ep.form_id = ?)
          AND (? IS NULL OR json_extract_string(ep.timepoint, '$.value') = ?)
          AND (? IS NULL OR i.indication_id = ?)
        ORDER BY i.indication_id, p.name, t.trial_id, te.level, te.registered_text""",
        (ids, *levels, form, form, week, week, ind, ind))
    out = []
    for r in rows:
        tp = json.loads(r["timepoint"]) if r["timepoint"] else None
        pr = PrecedentRow(
            r["product"], r["inn"], r["drug_class_id"], r["fda"], r["ema"], r["trial_id"], r["acronym"],
            r["phases"], r["level"], r["registered_text"], r["measurement_id"], r["form_id"], r["direction_id"],
            json.loads(r["threshold_components"]) if r["threshold_components"] else [],
            f"{tp.get('unit')} {tp.get('value')}" if isinstance(tp, dict) and tp.get("value") else None)
        pr.indication = r["indication"]
        pr.values = _values(con, "r.trial_endpoint_id = ?", (r["trial_endpoint_id"],))
        out.append(pr)
    built = con.execute("SELECT value FROM graph.meta WHERE key = 'built_at'").fetchone()
    return Precedent(measurement, ids, out, built[0] if built else None, comments(con, measurement_ids=ids))


def comments(con, *, product: str | None = None, measurement_ids: list[str] | None = None,
             stance: str | None = None, agency: str | None = None) -> list[CommentRow]:
    """Regulator comments, each with its verbatim quote and where it is."""
    if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'graph' "
                       "AND table_name = 'comment'").fetchone()[0]:
        return []  # a database built before comments existed
    rows = _rows(con, """
        SELECT p.name AS product, c.agency, d.title AS document, d.url, ps.locator, c.stance, c.point, c.quote,
               coalesce(t.acronym, c.trial_id) AS trial, c.measurement_id, c.method, c.model
        FROM graph.comment c
        JOIN graph.product p USING (product_id)
        JOIN graph.document d USING (doc_id)
        JOIN graph.passage ps USING (passage_id)
        LEFT JOIN graph.trial t ON t.trial_id = c.trial_id
        WHERE (? IS NULL OR lower(p.inn) = lower(?) OR lower(p.name) = lower(?))
          AND (? IS NULL OR c.measurement_id IN (SELECT unnest(?)))
          AND (? IS NULL OR c.stance = ?)
          AND (? IS NULL OR c.agency = upper(?))
        ORDER BY p.name, c.agency, d.title, ps.locator""",
        (product, product, product, measurement_ids, measurement_ids, stance, stance, agency, agency))
    return [CommentRow(**r) for r in rows]


def _values(con, where: str, params) -> list[Value]:
    rows = _rows(con, f"""
        SELECT a.title AS arm, a.role, r.value_text, r.unit, r.n, r.source, ps.locator, ps.text, r.link_method
        FROM graph.result r
        LEFT JOIN graph.arm a USING (arm_id)
        JOIN graph.passage ps ON ps.passage_id = r.passage_id
        WHERE {where}
        ORDER BY CASE r.source WHEN 'ctgov' THEN 0 WHEN 'fda_label' THEN 1 ELSE 2 END, a.role DESC, a.title""", params)
    return [Value(r["arm"], r["role"], r["value_text"], r["unit"], r["n"], r["source"], r["locator"], r["text"],
                  r["link_method"]) for r in rows]


def as_json(obj) -> str:
    from dataclasses import asdict, is_dataclass

    return json.dumps(asdict(obj) if is_dataclass(obj) else obj, indent=2, default=str)


def crosscheck(con, tolerance: float = 0.5) -> list[dict]:
    """Every FDA label and EU SmPC value placed on a registered endpoint and
    arm, beside the registry's value for the same endpoint and arm. `agrees`
    is within the label's own rounding (1.1 agrees with 1.077, 1.10 does not
    with 1.01), or for a percentage within `tolerance` points, since labels
    round percentages to whole numbers. A label in mL is compared with a
    registry in litres ×1000."""
    return _rows(con, """
        SELECT l.source, l.trial_id, t.acronym, te.level, l.row_label, a.title AS arm,
               l.value_text AS label_value,
               CASE WHEN registry_pct IS NOT NULL AND c.value_num <> registry_pct
                    THEN printf('%s/%d (%.1f%%)', c.value_text, c.n, registry_pct)
                    WHEN scale <> 1 THEN printf('%s %s', c.value_text, c.unit)
                    ELSE c.value_text END AS registry_value,
               abs(l.value_num - ref) <= CASE WHEN is_pct THEN greatest(half_unit, ?) ELSE half_unit END + 1e-9 AS agrees,
               pl.locator AS label_locator, pc.locator AS registry_locator
        FROM graph.result l
        JOIN graph.result c ON c.trial_endpoint_id = l.trial_endpoint_id AND c.arm_id = l.arm_id AND c.source = 'ctgov'
        JOIN graph.passage pl ON pl.passage_id = l.passage_id
        -- A registry that posts a count of participants where the label prints
        -- a percentage is compared as count / analysed n.
        CROSS JOIN LATERAL (SELECT CASE
            WHEN (contains(l.value_text, '%') OR l.unit = '%') AND contains(lower(c.unit), 'participant') AND NOT contains(lower(c.unit), 'percent') AND c.n > 0
            THEN c.value_num * 100.0 / c.n END AS registry_pct,
            -- "LS Mean Change from baseline mL" against a registry in litres.
            CASE WHEN regexp_matches(pl.text, '\\bmL\\b') AND regexp_matches(lower(coalesce(c.unit, '')), '^(l|liters?|litres?)\\b')
                 THEN 1000.0 ELSE 1.0 END AS scale,
            0.5 / power(10, length(coalesce(regexp_extract(l.value_text, '-?\\d+(?:\\.(\\d+))?', 1), ''))) AS half_unit) pct
        CROSS JOIN LATERAL (SELECT coalesce(registry_pct, c.value_num * scale) AS ref,
            (registry_pct IS NOT NULL OR l.unit = '%' OR contains(l.value_text, '%')
             OR contains(lower(coalesce(c.unit, '')), 'percent')) AS is_pct) r
        JOIN graph.arm a ON a.arm_id = l.arm_id
        JOIN graph.trial t ON t.trial_id = l.trial_id
        JOIN graph.trial_endpoint te ON te.trial_endpoint_id = l.trial_endpoint_id
        JOIN graph.passage pc ON pc.passage_id = c.passage_id
        WHERE l.source IN ('fda_label', 'ema_smpc')
          -- A registry that posts percentages of participants (at week 8, 16,
          -- ...) has nothing to say about a median time in days.
          AND NOT (contains(lower(coalesce(c.unit, '')), 'percent') AND l.unit IS DISTINCT FROM '%'
                   AND NOT regexp_matches(l.value_text || ' ' || l.row_label, '%|proportion|percent|responder', 'i'))
        -- Several registry values for one endpoint and arm (one per week):
        -- the label's value is compared with the closest.
        QUALIFY row_number() OVER (PARTITION BY l.result_id ORDER BY abs(l.value_num - ref) NULLS LAST) = 1
        ORDER BY agrees, l.source, l.trial_id, te.level, l.row_label, a.title""", (tolerance,))
