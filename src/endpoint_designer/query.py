"""Read-only queries over the graph. These are what the CLI prints and what
the MCP server will expose, unchanged."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field

import duckdb


class NotFound(KeyError):
    """No product, trial, measurement, indication or passage by that name."""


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
    passage_id: str | None = None  # `designer passage <id>`: the cell in its document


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
    # Label, SmPC and publication values with no registered endpoint to sit on.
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
    passage_id: str | None = None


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
        raise NotFound(f"no product {inn!r} in this database")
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
    trials = [tt for c in sorted(cited, key=lambda r: r["nct_id"])
              if (tt := _trial_trace(con, c["nct_id"], levels, c["sentence"])) is not None]
    built = con.execute("SELECT value FROM graph.meta WHERE key = 'built_at'").fetchone()
    return Trace(p, decisions, ind_passages, trials, built[0] if built else None,
                 comments(con, product=p["inn"]))


def _trial_trace(con, trial_id: str, levels: tuple[str, ...], label_citation: str | None) -> TrialTrace | None:
    """One trial: its endpoints at `levels` (primary ones always, others when
    they carry a value), the numbers from every source, label values not
    placed on a registered endpoint, and its publications."""
    t = _rows(con, "SELECT * FROM graph.trial WHERE trial_id = ?", (trial_id,))
    if not t:
        return None
    t = t[0]
    tt = TrialTrace(t["trial_id"], t["acronym"], t["title"], t["phases"], t["enrollment"], t["has_results"],
                    label_citation)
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
        con, "r.trial_id = ? AND r.trial_endpoint_id IS NULL AND r.source IN ('fda_label', 'ema_smpc', 'publication')",
        (t["trial_id"],))
    tt.publications = _rows(con, """
        SELECT pub.pmid, pub.title, pub.journal, pub.pub_date,
               json_extract_string(e.attrs, '$.registry_reference_type') AS registry_type, e.method,
               json_extract(e.attrs, '$.reports_results')::BOOLEAN AS reports_results
        FROM graph.edge e JOIN graph.publication pub ON pub.pmid = e.src_id
        WHERE e.rel = 'ABOUT_TRIAL' AND e.dst_id = ?
        QUALIFY row_number() OVER (PARTITION BY pub.pmid ORDER BY registry_type NULLS LAST) = 1
        ORDER BY (registry_type = 'RESULT') DESC NULLS LAST, reports_results DESC NULLS LAST, pub.pub_date""",
        (t["trial_id"],))
    return tt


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
    development: str | None = None  # a pipeline product: where it stands (no label, no authorisation)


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
        raise NotFound(f"no measurement matches {text!r}")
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
        raise NotFound(f"no indication matches {text!r}; this database has: {known}")
    return rows[0][0]


# A product's standing per agency and indication: an FDA approval or
# supplement, or an EMA withdrawal, names its indication; an EMA authorisation
# counts where the authorised indication text names it.
_STATUS_CTE = """status AS (
            SELECT a.product_id, a.agency, ie.dst_id AS indication_id,
                   string_agg(d.kind || ' ' || coalesce(d.action_date, '?'), '; ' ORDER BY d.action_date) AS actions
            FROM graph.application a JOIN graph.decision d USING (application_id)
            JOIN graph.edge ie ON ie.dst_type = 'indication' AND (
                 (ie.src_type = 'decision' AND ie.src_id = d.decision_id AND ie.rel = 'FOR_INDICATION')
              OR (d.kind = 'marketing_authorisation' AND ie.src_type = 'application'
                  AND ie.src_id = a.application_id AND ie.rel = 'INDICATED_FOR'))
            GROUP BY 1, 2, 3)"""


def precedent(con, measurement: str, *, levels: tuple[str, ...] = ("primary", "secondary"),
              form: str | None = None, week: str | None = None, same_concept: bool = True,
              indication: str | None = None) -> Precedent:
    """Every registered endpoint on a measurement, across products: the
    product's regulatory standing for the indication, the trial, the
    conformed endpoint and the numbers from each source."""
    ids = resolve_measurements(con, measurement, same_concept)
    ind = resolve_indication(con, indication) if indication else None
    rows = _rows(con, f"""
        WITH {_STATUS_CTE}
        SELECT p.name AS product, p.inn, p.drug_class_id, p.development, i.indication_id, i.label AS indication,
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
        pr.development = r["development"]
        pr.values = _values(con, "r.trial_endpoint_id = ?", (r["trial_endpoint_id"],))
        out.append(pr)
    built = con.execute("SELECT value FROM graph.meta WHERE key = 'built_at'").fetchone()
    return Precedent(measurement, ids, out, built[0] if built else None, comments(con, measurement_ids=ids))


def comments(con, *, product: str | None = None, measurement_ids: list[str] | None = None,
             stance: str | None = None, agency: str | None = None, trial_id: str | None = None) -> list[CommentRow]:
    """Regulator comments, each with its verbatim quote and where it is."""
    if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'graph' "
                       "AND table_name = 'comment'").fetchone()[0]:
        return []  # a database built before comments existed
    rows = _rows(con, """
        SELECT p.name AS product, c.agency, d.title AS document, d.url, ps.locator, c.stance, c.point, c.quote,
               coalesce(t.acronym, c.trial_id) AS trial, c.measurement_id, c.method, c.model, c.passage_id
        FROM graph.comment c
        JOIN graph.product p USING (product_id)
        JOIN graph.document d USING (doc_id)
        JOIN graph.passage ps USING (passage_id)
        LEFT JOIN graph.trial t ON t.trial_id = c.trial_id
        WHERE (? IS NULL OR lower(p.inn) = lower(?) OR lower(p.name) = lower(?))
          AND (? IS NULL OR c.measurement_id IN (SELECT unnest(?)))
          AND (? IS NULL OR c.stance = ?)
          AND (? IS NULL OR c.agency = upper(?))
          -- A comment names one trial, or is linked to the trial's endpoints on
          -- the measurement it judges.
          AND (? IS NULL OR c.trial_id = ? OR EXISTS (
               SELECT 1 FROM graph.edge e JOIN graph.trial_endpoint te ON te.trial_endpoint_id = e.dst_id
               WHERE e.src_type = 'comment' AND e.src_id = c.comment_id AND e.rel = 'COMMENTS_ON'
                 AND te.trial_id = ?))
        ORDER BY p.name, c.agency, d.title, ps.locator""",
        (product, product, product, measurement_ids, measurement_ids, stance, stance, agency, agency,
         trial_id, trial_id, trial_id))
    return [CommentRow(**r) for r in rows]


def _values(con, where: str, params) -> list[Value]:
    rows = _rows(con, f"""
        SELECT a.title AS arm, a.role, r.value_text, r.unit, r.n, r.source, ps.locator, ps.text, r.link_method,
               r.passage_id
        FROM graph.result r
        LEFT JOIN graph.arm a USING (arm_id)
        JOIN graph.passage ps ON ps.passage_id = r.passage_id
        WHERE {where}
        ORDER BY CASE r.source WHEN 'ctgov' THEN 0 WHEN 'fda_label' THEN 1 WHEN 'ema_smpc' THEN 2 ELSE 3 END,
                 a.role DESC, a.title""", params)
    return [Value(r["arm"], r["role"], r["value_text"], r["unit"], r["n"], r["source"], r["locator"], r["text"],
                  r["link_method"], r["passage_id"]) for r in rows]


def as_json(obj) -> str:
    from dataclasses import asdict, is_dataclass

    return json.dumps(asdict(obj) if is_dataclass(obj) else obj, indent=2, default=str)


def crosscheck(con, tolerance: float = 0.5) -> list[dict]:
    """Every FDA label, EU SmPC and publication value placed on a registered
    endpoint and arm, beside the registry's value for the same endpoint and arm. `agrees`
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
        WHERE l.source IN ('fda_label', 'ema_smpc', 'publication')
          -- A registry that posts percentages of participants (at week 8, 16,
          -- ...) has nothing to say about a median time in days.
          AND NOT (contains(lower(coalesce(c.unit, '')), 'percent') AND l.unit IS DISTINCT FROM '%'
                   AND NOT regexp_matches(l.value_text || ' ' || l.row_label, '%|proportion|percent|responder', 'i'))
        -- Several registry values for one endpoint and arm (one per week):
        -- the label's value is compared with the closest.
        QUALIFY row_number() OVER (PARTITION BY l.result_id ORDER BY abs(l.value_num - ref) NULLS LAST) = 1
        ORDER BY agrees, l.source, l.trial_id, te.level, l.row_label, a.title""", (tolerance,))


def _built_at(con) -> str | None:
    built = con.execute("SELECT value FROM graph.meta WHERE key = 'built_at'").fetchone()
    return built[0] if built else None


def overview(con) -> dict:
    """What this database holds: each indication, its products with their FDA
    and EMA standing, and their trials."""
    meta = dict(con.execute("SELECT key, value FROM graph.meta").fetchall())
    rows = _rows(con, f"""
        WITH {_STATUS_CTE}
        SELECT i.indication_id, i.label AS indication, p.name AS product, p.inn, p.drug_class_id, p.development,
               fda.actions AS fda, ema.actions AS ema,
               list(coalesce(t.acronym, t.trial_id) || ' (' || t.trial_id || ')' ORDER BY t.trial_id) AS trials
        FROM graph.edge tested
        JOIN graph.product p ON p.product_id = tested.src_id
        JOIN graph.trial t ON t.trial_id = tested.dst_id
        JOIN graph.edge studies ON studies.src_type = 'trial' AND studies.src_id = t.trial_id AND studies.rel = 'STUDIES'
        JOIN graph.indication i ON i.indication_id = studies.dst_id
        LEFT JOIN status fda ON fda.product_id = p.product_id AND fda.agency = 'FDA' AND fda.indication_id = i.indication_id
        LEFT JOIN status ema ON ema.product_id = p.product_id AND ema.agency = 'EMA' AND ema.indication_id = i.indication_id
        WHERE tested.rel = 'TESTED_IN'
        GROUP BY ALL
        ORDER BY i.indication_id, p.name""")
    indications: dict[str, dict] = {}
    for r in rows:
        ind = indications.setdefault(r["indication_id"], {"indication_id": r["indication_id"],
                                                           "label": r["indication"], "products": []})
        ind["products"].append({k: r[k] for k in ("product", "inn", "drug_class_id", "fda", "ema", "development",
                                                  "trials") if k != "development" or r[k]})
    counts = {t: con.execute(f"SELECT count(*) FROM graph.{t}").fetchone()[0]
              for t in ("product", "trial", "trial_endpoint", "result", "comment", "passage")}
    return {"built_at": meta.get("built_at"), "scope": meta.get("scope"),
            "indications": list(indications.values()), "counts": counts}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def resolve_trial(con, ref: str) -> str:
    """The NCT id for an NCT id or a trial name ("SOLO 1", "solo-1", "Trial 5")."""
    t = ref.strip()
    rows = con.execute("SELECT trial_id, acronym FROM graph.trial").fetchall()
    for tid, _ in rows:
        if tid.lower() == t.lower():
            return tid
    hits = [tid for tid, ac in rows if ac and _norm(ac) == _norm(t)]
    if len(hits) == 1:
        return hits[0]
    near = [f"{ac} ({tid})" for tid, ac in rows if ac and _norm(t) and _norm(t) in _norm(ac)]
    if len(hits) > 1:
        raise NotFound(f"{ref!r} names more than one trial: {', '.join(hits)}")
    raise NotFound(f"no trial {ref!r} in this database" + (f"; did you mean {', '.join(sorted(near))}?" if near else ""))


@dataclass
class TrialView:
    trial: TrialTrace
    status: str | None
    sponsor: str | None
    start_date: str | None
    completion_date: str | None
    products: list[dict]
    indications: list[str]
    arms: list[dict]
    label_citations: list[dict]  # every label or SmPC sentence that cites the trial
    comments: list[CommentRow]
    built_at: str | None


def trial(con, ref: str, levels: tuple[str, ...] = ("primary", "secondary", "other")) -> TrialView:
    """One trial: its products, arms, endpoints with every source's numbers,
    the label sentences that cite it, and what regulators said about it."""
    tid = resolve_trial(con, ref)
    meta = _rows(con, "SELECT status, sponsor, start_date, completion_date FROM graph.trial WHERE trial_id = ?",
                 (tid,))[0]
    cites = _rows(con, """
        SELECT d.title AS document, ps.locator, ps.text, ps.passage_id
        FROM graph.edge e JOIN graph.passage ps ON ps.passage_id = e.passage_id
        JOIN graph.document d ON d.doc_id = e.src_id
        WHERE e.rel = 'CITES' AND e.dst_id = ?
        ORDER BY d.title, ps.locator""", (tid,))
    tt = _trial_trace(con, tid, levels, cites[0]["text"] if cites else None)
    products = _rows(con, """
        SELECT p.name, p.inn, p.drug_class_id FROM graph.edge e JOIN graph.product p ON p.product_id = e.src_id
        WHERE e.rel = 'TESTED_IN' AND e.dst_id = ? ORDER BY p.name""", (tid,))
    indications = [r[0] for r in con.execute("""
        SELECT i.label FROM graph.edge e JOIN graph.indication i ON i.indication_id = e.dst_id
        WHERE e.rel = 'STUDIES' AND e.src_id = ? ORDER BY 1""", (tid,)).fetchall()]
    arms = _rows(con, "SELECT title, role FROM graph.arm WHERE trial_id = ? AND role IS DISTINCT FROM 'difference' "
                      "ORDER BY role DESC, title", (tid,))
    return TrialView(tt, meta["status"], meta["sponsor"], meta["start_date"], meta["completion_date"], products,
                     indications, arms, cites, comments(con, trial_id=tid), _built_at(con))


@dataclass
class Comparison:
    trials: list[dict]  # nct_id, acronym, products, phases, enrollment
    # One row per conformed endpoint (measurement, form, timepoint), most
    # shared first: {"measurement_id", "form_id", "timepoint", "trials": {nct_id: [endpoint, ...]}}
    rows: list[dict]
    built_at: str | None


def compare(con, refs: list[str], levels: tuple[str, ...] = ("primary", "secondary")) -> Comparison:
    """Trials side by side, lined up on the conformed endpoint: the same
    measurement, form and timepoint in each trial, with its numbers."""
    views = [trial(con, r, levels) for r in refs]
    rows: dict[tuple, dict] = {}
    for v in views:
        for ep in v.trial.endpoints:
            c = ep.conformed
            if not c.get("measurement_id"):
                continue
            tp = c.get("timepoint")
            tp = json.loads(tp) if isinstance(tp, str) else tp
            week = f"{tp.get('unit')} {tp.get('value')}" if isinstance(tp, dict) and tp.get("value") else None
            key = (c["measurement_id"], c.get("form_id"), week)
            row = rows.setdefault(key, {"measurement_id": key[0], "form_id": key[1], "timepoint": key[2],
                                        "trials": {}})
            row["trials"].setdefault(v.trial.nct_id, []).append(ep)
    ordered = sorted(rows.values(), key=lambda r: (
        -len(r["trials"]),
        0 if any(ep.level == "primary" for eps in r["trials"].values() for ep in eps) else 1,
        r["measurement_id"], r["form_id"] or "", r["timepoint"] or ""))
    heads = [{"nct_id": v.trial.nct_id, "acronym": v.trial.acronym, "phases": v.trial.phases,
              "enrollment": v.trial.enrollment, "products": [p["name"] for p in v.products]} for v in views]
    return Comparison(heads, ordered, _built_at(con))


# Search groups, by document kind. Whatever is not named is a regulator's
# assessment (EPAR, variation report, FDA review, withdrawal Q&A).
_GROUPS = {"fda_label": "label", "eu_smpc": "label", "registry_record": "registry",
           "publication_record": "publication", "publication_abstract": "publication", "drugsfda_record": "approval",
           "ema_medicines_report": "approval"}
SEARCH_GROUPS = ("regulator", "label", "registry", "publication", "approval")
_STOP = frozenset("a an and are as at be by for from in is it of on or that the this to was were with".split())


def _tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+(?:[-'’][a-z0-9]+)*", text.lower()):
        if w in _STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # exacerbations -> exacerbation
        out.append(w)
    return out


@dataclass
class Hit:
    passage_id: str
    score: float
    group: str          # regulator | label | registry | publication | approval
    document: str
    url: str | None
    locator: str
    text: str
    products: list[str]


def search(con, text: str, *, limit: int = 10, group: str | None = None, product: str | None = None) -> list[Hit]:
    """BM25 over every quoted passage in the database (label and SmPC
    sentences and cells, registry results, regulator paragraphs, abstracts'
    titles), best first. Runs in Python on the whole passage table: no
    extension to download."""
    terms = list(dict.fromkeys(_tokens(text)))
    if not terms:
        return []
    rows = con.execute("""
        WITH doc_product AS (
            SELECT h.dst_id AS doc_id, p.name FROM graph.edge h
            JOIN graph.application a ON a.application_id = h.src_id AND h.src_type = 'application'
            JOIN graph.product p USING (product_id) WHERE h.rel = 'HAS_DOCUMENT'
            UNION SELECT h.dst_id, p.name FROM graph.edge h
            JOIN graph.decision d ON d.decision_id = h.src_id AND h.src_type = 'decision'
            JOIN graph.application a USING (application_id)
            JOIN graph.product p ON p.product_id = a.product_id WHERE h.rel = 'HAS_DOCUMENT'
            UNION SELECT c.doc_id, p.name FROM graph.comment c JOIN graph.product p USING (product_id)
            UNION SELECT d.doc_id, p.name FROM graph.document d
            JOIN graph.edge t ON t.rel = 'TESTED_IN' AND d.kind = 'registry_record' AND starts_with(d.title, t.dst_id)
            JOIN graph.product p ON p.product_id = t.src_id
            UNION SELECT pub.doc_id, p.name FROM graph.publication pub
            JOIN graph.edge a ON a.rel = 'ABOUT_TRIAL' AND a.src_id = pub.pmid
            JOIN graph.edge t ON t.rel = 'TESTED_IN' AND t.dst_id = a.dst_id
            JOIN graph.product p ON p.product_id = t.src_id)
        SELECT ps.passage_id, ps.text, ps.locator, d.kind, d.title, d.url,
               list(DISTINCT dp.name ORDER BY dp.name) FILTER (WHERE dp.name IS NOT NULL) AS products
        FROM graph.passage ps JOIN graph.document d USING (doc_id)
        LEFT JOIN doc_product dp USING (doc_id)
        GROUP BY ALL""").fetchall()
    want_product = product.lower() if product else None
    if want_product:
        names = {r[0].lower(): r[1] for r in con.execute("SELECT inn, name FROM graph.product").fetchall()}
        want_product = names.get(want_product, product).lower()
    docs = []
    for pid, body, locator, kind, title, url, products in rows:
        g = _GROUPS.get(kind, "regulator")
        if group and g != group:
            continue
        if want_product and want_product not in [p.lower() for p in products or []]:
            continue
        docs.append((pid, body, locator, g, title, url, products or [], Counter(_tokens(f"{title} {body}"))))
    if not docs:
        return []
    n = len(docs)
    avg = sum(sum(d[7].values()) for d in docs) / n
    df = {t: sum(1 for d in docs if t in d[7]) for t in terms}
    k1, b = 1.2, 0.75
    scored = []
    for pid, body, locator, g, title, url, products, tf in docs:
        length = sum(tf.values())
        score = 0.0
        for t in terms:
            f = tf.get(t, 0)
            if f:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg))
        if score > 0:
            scored.append(Hit(pid, round(score, 3), g, title, url, locator, body, products))
    scored.sort(key=lambda h: -h.score)
    return scored[:limit]


def passage(con, passage_id: str) -> dict:
    """One passage, verbatim, with its document and everything in the graph it
    is the evidence for."""
    rows = _rows(con, """
        SELECT ps.passage_id, ps.kind, ps.locator, ps.text, d.title AS document, d.kind AS document_kind,
               d.url, d.version, d.effective_date, d.fetched_at, d.cache_path
        FROM graph.passage ps JOIN graph.document d USING (doc_id) WHERE ps.passage_id = ?""", (passage_id,))
    if not rows:
        raise NotFound(f"no passage {passage_id!r} in this database")
    out = rows[0]
    out["evidence_for"] = _rows(con, """
        SELECT src_type, src_id, rel, dst_type, dst_id, method, confidence
        FROM graph.edge WHERE passage_id = ? AND rel NOT IN ('REPORTS', 'STATES')
        ORDER BY rel, src_id, dst_id""", (passage_id,))
    out["results"] = _rows(con, """
        SELECT coalesce(t.acronym, r.trial_id) AS trial, te.registered_text AS endpoint, a.title AS arm,
               r.value_text AS value, r.unit, r.n, r.source, r.link_method
        FROM graph.result r LEFT JOIN graph.trial t USING (trial_id)
        LEFT JOIN graph.trial_endpoint te USING (trial_endpoint_id)
        LEFT JOIN graph.arm a USING (arm_id)
        WHERE r.passage_id = ?""", (passage_id,))
    out["comments"] = _rows(con, """
        SELECT p.name AS product, c.agency, c.stance, c.point, c.quote, c.measurement_id
        FROM graph.comment c JOIN graph.product p USING (product_id) WHERE c.passage_id = ?""", (passage_id,))
    return out


_SYMBOL = {">=": "≥", "<=": "≤", ">": ">", "<": "<", "=": "="}


def _number(v: float) -> str:
    return f"{v:g}"


def criterion_text(conformed: dict) -> str:
    """A responder criterion in words: "score ≤1 and change ≥2 points (decrease)"."""
    parts = []
    for c in conformed.get("threshold_components") or []:
        cmp = _SYMBOL.get(c["comparator"], c["comparator"])
        unit = c.get("unit") or ""
        unit = unit if unit == "%" else f" {unit}" if unit else ""
        sense = f" ({c['sense']})" if c.get("sense") else ""
        if c["kind"] == "absolute":
            parts.append(f"score {cmp}{_number(c['value'])}{unit}")
        elif c["kind"] == "percent_change":
            parts.append(f"{cmp}{_number(c['value'])}% {c.get('sense') or 'change'}")
        else:
            parts.append(f"change {cmp}{_number(c['value'])}{unit}{sense}")
    if parts:
        return " and ".join(parts)
    if conformed.get("threshold_value") is not None:
        cmp = _SYMBOL.get(conformed.get("threshold_comparator"), conformed.get("threshold_comparator") or "")
        return f"threshold {cmp}{_number(conformed['threshold_value'])} {conformed.get('threshold_unit') or ''}".strip()
    return ""
