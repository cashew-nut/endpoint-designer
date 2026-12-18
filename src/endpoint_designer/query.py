"""Read-only queries over the graph. These are what the CLI prints and what
the MCP server will expose, unchanged."""
from __future__ import annotations

import functools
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
    # Oncology: what the number is (median, events, proportion), the
    # population it is about and the data cut it comes from.
    statistic: str | None = None
    population: str | None = None
    analysis: str | None = None


@dataclass
class Effect:
    """A comparison between two arms (a hazard ratio, a difference in
    response rates), with its interval, p-value, population and data cut."""

    source: str
    measure: str
    experimental: str | None
    control: str | None
    value: str
    lower: float | None
    upper: float | None
    ci_level: float | None
    p_value: str | None
    population: str | None
    analysis: str | None
    row_label: str | None
    locator: str
    passage_id: str

    def shown(self) -> str:
        ci = (f" ({self.lower:g}, {self.upper:g})" if self.lower is not None and self.upper is not None
              and f"({self.lower:g}" not in self.value.replace(" ", "") else "")
        return f"{self.value}{ci}{f'; p {self.p_value}' if self.p_value and self.p_value not in self.value else ''}"


@dataclass
class EndpointPrecedent:
    trial_endpoint_id: str
    level: str
    registered_text: str
    time_frame: str | None
    conformed: dict
    values: list[Value] = field(default_factory=list)
    effects: list[Effect] = field(default_factory=list)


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
    unplaced_effects: list[Effect] = field(default_factory=list)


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
    trial_id: str | None = None  # the NCT id behind `trial`
    named_endpoint_id: str | None = None  # oncology: pfs, os


@dataclass
class Trace:
    product: dict
    decisions: list[dict]
    indication_passages: list[dict]
    trials: list[TrialTrace]
    built_at: str | None
    comments: list[CommentRow] = field(default_factory=list)
    surrogates: list[dict] = field(default_factory=list)  # FDA's surrogate endpoints for the indication


class StaleDatabase(NotFound):
    """The database was built by an older version of this code: it lacks columns the queries need."""


def connect(db_path) -> duckdb.DuckDBPyConnection:
    """Open the database read-only, after checking that it has every column this version reads."""
    con = duckdb.connect(str(db_path), read_only=True)
    have = set(con.execute("SELECT table_name, column_name FROM information_schema.columns "
                           "WHERE table_schema = 'graph'").fetchall())
    missing = sorted(_expected_columns() - have)
    if missing:
        con.close()
        shown = ", ".join(f"{t}.{c}" for t, c in missing[:4]) + (f" and {len(missing) - 4} more" if len(missing) > 4 else "")
        raise StaleDatabase(f"{db_path} was built by an older version of endpoint-designer (it has no {shown}): "
                            "run `uv run designer build` to rebuild it")
    return con


@functools.cache
def _expected_columns() -> frozenset[tuple[str, str]]:
    from .schema import DDL

    mem = duckdb.connect()
    mem.execute(DDL)
    cols = frozenset(mem.execute("SELECT table_name, column_name FROM information_schema.columns "
                                 "WHERE table_schema = 'graph'").fetchall())
    mem.close()
    return cols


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
        SELECT d.decision_id, a.agency, a.number, d.kind, d.submission, d.status, d.action_date, d.population,
               d.basis, i.label AS indication, e.method AS indication_method
        FROM graph.application a
        JOIN graph.decision d USING (application_id)
        LEFT JOIN graph.edge e ON e.src_type = 'decision' AND e.src_id = d.decision_id AND e.rel = 'FOR_INDICATION'
        LEFT JOIN graph.indication i ON i.indication_id = e.dst_id
        WHERE a.product_id = ?
        ORDER BY d.action_date""", (p["product_id"],))
    _lifecycle(con, decisions)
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
    surrogate = surrogates(con, {d["decision_id"] for d in decisions
                                 if d["kind"] in ("accelerated_approval", "conditional_ma")})
    return Trace(p, decisions, ind_passages, trials, built[0] if built else None,
                 comments(con, product=p["inn"]), surrogate)


# Oncology: what an accelerated or conditional approval rests on, what it
# obliges, and what ended it. Each decision dict gains `obligations`,
# `evidence` (quotes for its kind and basis) and `follows` (for a conversion
# or withdrawal, the accelerated approval it ends).
_LIFECYCLE_RELS = ("LISTED_IN", "BASIS_STATED_IN", "CONVERTS", "WITHDRAWS")


def _lifecycle(con, decisions: list[dict]) -> None:
    ids = [d["decision_id"] for d in decisions]
    if not ids:
        return
    obligations = _rows(con, """
        SELECT o.decision_id, o.agency, o.reference, o.description, o.projected_completion, o.trial_id,
               t.acronym AS trial, o.passage_id
        FROM graph.obligation o LEFT JOIN graph.trial t USING (trial_id)
        WHERE o.decision_id IN (SELECT unnest(?))
        ORDER BY o.reference""", (ids,))
    links = _rows(con, """
        SELECT e.src_id AS decision_id, e.rel, e.dst_id, ps.text, ps.locator, doc.title AS document, e.passage_id
        FROM graph.edge e JOIN graph.passage ps USING (passage_id) JOIN graph.document doc ON doc.doc_id = ps.doc_id
        WHERE e.src_type = 'decision' AND e.src_id IN (SELECT unnest(?)) AND e.rel IN (SELECT unnest(?))
        ORDER BY e.rel""", (ids, list(_LIFECYCLE_RELS)))
    by_id = {d["decision_id"]: d for d in decisions}
    for d in decisions:
        d["obligations"], d["evidence"], d["follows"] = [], [], None
    for o in obligations:
        by_id[o.pop("decision_id")]["obligations"].append(o)
    for ln in links:
        d = by_id[ln["decision_id"]]
        if ln["rel"] in ("CONVERTS", "WITHDRAWS"):
            ended = by_id.get(ln["dst_id"])
            d["follows"] = f"{ended['kind'].replace('_', ' ')} {ended['action_date']}" if ended else ln["dst_id"]
        elif not any(e["passage_id"] == ln["passage_id"] for e in d["evidence"]):
            d["evidence"].append({"text": ln["text"], "document": ln["document"], "locator": ln["locator"],
                                  "passage_id": ln["passage_id"]})


def surrogates(con, decision_ids: set[str]) -> list[dict]:
    """FDA's surrogate endpoint table rows for the indications these
    decisions are for: guidance on what an accelerated approval there can
    rest on."""
    if not decision_ids:
        return []
    out = []
    for ind, attrs in con.execute("""
            SELECT DISTINCT i.label, s.attrs FROM graph.edge f
            JOIN graph.edge s ON s.rel = 'LISTS_SURROGATES_FOR' AND s.dst_id = f.dst_id
            JOIN graph.indication i ON i.indication_id = f.dst_id
            WHERE f.src_type = 'decision' AND f.rel = 'FOR_INDICATION' AND f.src_id IN (SELECT unnest(?))""",
                                  (list(decision_ids),)).fetchall():
        out += [{"indication": ind, **r} for r in json.loads(attrs)["rows"]]
    return out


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
               ep.timepoint, ep.review_reason, ep.named_endpoint_id, ep.response_criteria, ep.assessor
        FROM graph.trial_endpoint te JOIN graph.endpoint ep USING (endpoint_id)
        WHERE te.trial_id = ? AND te.level IN ({', '.join('?' for _ in levels)})
        ORDER BY te.level, te.registered_text""", (t["trial_id"], *levels))
    for e in eps:
        ep = EndpointPrecedent(e["trial_endpoint_id"], e["level"], e["registered_text"], e["time_frame"], {
            k: e[k] for k in ("conform_status", "measurement_id", "form_id", "reference_id", "direction_id",
                              "threshold_comparator", "threshold_value", "threshold_unit",
                              "threshold_components", "timepoint",
                              "review_reason", "named_endpoint_id", "response_criteria",
                              "assessor") if e[k] is not None})
        if "threshold_components" in ep.conformed:
            ep.conformed["threshold_components"] = json.loads(ep.conformed["threshold_components"])
        ep.values = _values(con, "r.trial_endpoint_id = ?", (e["trial_endpoint_id"],))
        ep.effects = _effects(con, "x.trial_endpoint_id = ?", (e["trial_endpoint_id"],))
        if ep.values or ep.effects or e["level"] == "primary":
            tt.endpoints.append(ep)
    tt.unplaced_label_values = _values(
        con, "r.trial_id = ? AND r.trial_endpoint_id IS NULL AND r.source IN ('fda_label', 'ema_smpc', 'publication')",
        (t["trial_id"],))
    tt.unplaced_effects = _effects(con, "x.trial_id = ? AND x.trial_endpoint_id IS NULL", (t["trial_id"],))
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
    effects: list[Effect] = field(default_factory=list)  # oncology: comparisons between arms (HR)
    facets: dict[str, list[str]] = field(default_factory=dict)  # oncology: biomarker, line, setting


@dataclass
class Precedent:
    query: str
    measurements: list[str]
    rows: list[PrecedentRow]
    built_at: str | None
    comments: list[CommentRow] = field(default_factory=list)  # regulators on these measurements
    named_endpoints: list[str] = field(default_factory=list)  # oncology: what the query named (pfs)
    facets: dict[str, list[str]] = field(default_factory=dict)  # facet filters, as resolved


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
        WHERE parent_id IS NULL AND (lower(indication_id) = ? OR contains(lower(label), ?))
        ORDER BY lower(indication_id) = ? DESC, indication_id""", (t, t, t)).fetchall()
    if not rows:
        known = ", ".join(r[0] for r in con.execute("SELECT indication_id FROM graph.indication WHERE parent_id IS NULL ORDER BY 1").fetchall())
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
              OR (d.kind IN ('marketing_authorisation', 'conditional_ma') AND ie.src_type = 'application'
                  AND ie.src_id = a.application_id AND ie.rel = 'INDICATED_FOR'))
            GROUP BY 1, 2, 3)"""


def resolve_named_endpoints(con, text: str) -> list[str]:
    """Named endpoint ids (pfs, os, dor) for what a person typed: an id, a
    synonym ("PFS", "progression-free survival") or the label."""
    t = text.strip().lower()
    return [r[0] for r in con.execute("""
        SELECT id FROM vocab.named_endpoints WHERE lower(id) = ? OR lower(label) = ?
        UNION SELECT term_id FROM vocab.synonyms WHERE dimension = 'named_endpoint' AND lower(synonym) = ?
        ORDER BY 1""", (t, t, t)).fetchall()]


def precedent(con, measurement: str, *, levels: tuple[str, ...] = ("primary", "secondary"),
              form: str | None = None, week: str | None = None, same_concept: bool = True,
              indication: str | None = None, biomarker: str | None = None, line: str | None = None,
              setting: str | None = None, drug_classes: list[str] | None = None) -> Precedent:
    """Every registered endpoint on a measurement (or, in oncology, a named
    endpoint: PFS, OS, DoR), across products: the product's regulatory
    standing for the indication, the trial, the conformed endpoint and the
    numbers from each source. `biomarker`, `line` and `setting` keep the
    trials whose facets (graph.trial_facet) match; `drug_classes` keeps the
    products of those classes (vocab.drug_classes ids)."""
    try:
        ids, named = resolve_measurements(con, measurement, same_concept), []
    except NotFound:
        named = resolve_named_endpoints(con, measurement)
        if not named:
            raise NotFound(f"no measurement matches {measurement!r}, nor a named endpoint (PFS, OS)") from None
        ids = []
    ind = resolve_indication(con, indication) if indication else None
    from . import facets as _facets

    wanted = {f: _facets.resolve(con, f, v) for f, v in (("biomarker", biomarker), ("line", line),
                                                         ("setting", setting)) if v}
    facet_sql = "".join(f"""
          AND EXISTS (SELECT 1 FROM graph.trial_facet f WHERE f.trial_id = t.trial_id AND f.facet = '{f}'
                      AND f.value IN (SELECT unnest(?)))""" for f in wanted)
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
        WHERE tested.rel = 'TESTED_IN'
          AND (ep.measurement_id IN (SELECT unnest(?)) OR ep.named_endpoint_id IN (SELECT unnest(?)))
          AND te.level IN ({', '.join('?' for _ in levels)})
          AND (? IS NULL OR ep.form_id = ?)
          AND (? IS NULL OR json_extract_string(ep.timepoint, '$.value') = ?)
          AND (? IS NULL OR i.indication_id = ?)
          AND (? IS NULL OR p.drug_class_id IN (SELECT unnest(?))){facet_sql}
        ORDER BY i.indication_id, p.name, t.trial_id, te.level, te.registered_text""",
        (ids, named, *levels, form, form, week, week, ind, ind, drug_classes, drug_classes, *wanted.values()))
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
        pr.effects = _effects(con, "x.trial_endpoint_id = ?", (r["trial_endpoint_id"],))
        out.append(pr)
    tf = _facets.of_trials(con, sorted({r.nct_id for r in out}))
    for r in out:
        r.facets = tf.get(r.nct_id, {})
    built = con.execute("SELECT value FROM graph.meta WHERE key = 'built_at'").fetchone()
    said = comments(con, measurement_ids=ids or None, named_endpoint_ids=named or None)
    if wanted:
        # Only what was said about these trials, or about these products' programmes.
        trials, products = {r.nct_id for r in out}, {r.product for r in out}
        said = [c for c in said if c.product in products and (c.trial_id is None or c.trial_id in trials)]
    return Precedent(measurement, ids, out, built[0] if built else None, said, named, wanted)


def comments(con, *, product: str | None = None, measurement_ids: list[str] | None = None,
             stance: str | None = None, agency: str | None = None, trial_id: str | None = None,
             named_endpoint_ids: list[str] | None = None) -> list[CommentRow]:
    """Regulator comments, each with its verbatim quote and where it is."""
    if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'graph' "
                       "AND table_name = 'comment'").fetchone()[0]:
        return []  # a database built before comments existed
    rows = _rows(con, """
        SELECT p.name AS product, c.agency, d.title AS document, d.url, ps.locator, c.stance, c.point, c.quote,
               coalesce(t.acronym, c.trial_id) AS trial, c.measurement_id, c.method, c.model, c.passage_id,
               c.trial_id, c.named_endpoint_id
        FROM graph.comment c
        JOIN graph.product p USING (product_id)
        JOIN graph.document d USING (doc_id)
        JOIN graph.passage ps USING (passage_id)
        LEFT JOIN graph.trial t ON t.trial_id = c.trial_id
        WHERE (? IS NULL OR lower(p.inn) = lower(?) OR lower(p.name) = lower(?))
          AND (? IS NULL OR c.measurement_id IN (SELECT unnest(?)))
          AND (? IS NULL OR c.named_endpoint_id IN (SELECT unnest(?)))
          AND (? IS NULL OR c.stance = ?)
          AND (? IS NULL OR c.agency = upper(?))
          -- A comment names one trial, or is linked to the trial's endpoints on
          -- the measurement it judges.
          AND (? IS NULL OR c.trial_id = ? OR EXISTS (
               SELECT 1 FROM graph.edge e JOIN graph.trial_endpoint te ON te.trial_endpoint_id = e.dst_id
               WHERE e.src_type = 'comment' AND e.src_id = c.comment_id AND e.rel = 'COMMENTS_ON'
                 AND te.trial_id = ?))
        ORDER BY p.name, c.agency, d.title, ps.locator""",
        (product, product, product, measurement_ids, measurement_ids, named_endpoint_ids, named_endpoint_ids,
         stance, stance, agency, agency,
         trial_id, trial_id, trial_id))
    return [CommentRow(**r) for r in rows]


_ANALYSIS_SQL = """nullif(concat_ws(' ', CASE WHEN an.kind <> 'not_stated' THEN an.kind END,
                                    CASE WHEN an.data_cutoff IS NOT NULL THEN 'cut-off ' || an.data_cutoff END), '')"""


def _values(con, where: str, params) -> list[Value]:
    rows = _rows(con, f"""
        SELECT a.title AS arm, a.role, r.value_text, r.unit, r.n, r.source, ps.locator, ps.text, r.link_method,
               r.passage_id, r.estimate, pop.label AS population, {_ANALYSIS_SQL} AS analysis
        FROM graph.result r
        LEFT JOIN graph.arm a USING (arm_id)
        LEFT JOIN graph.population pop ON pop.population_id = r.population_id
        LEFT JOIN graph.analysis an ON an.analysis_id = r.analysis_id
        JOIN graph.passage ps ON ps.passage_id = r.passage_id
        WHERE {where}
        ORDER BY CASE r.source WHEN 'ctgov' THEN 0 WHEN 'fda_label' THEN 1 WHEN 'ema_smpc' THEN 2 ELSE 3 END,
                 pop.label NULLS FIRST, r.estimate NULLS FIRST, a.role DESC, a.title""", params)
    return [Value(r["arm"], r["role"], r["value_text"], r["unit"], r["n"], r["source"], r["locator"], r["text"],
                  r["link_method"], r["passage_id"], r["estimate"], r["population"], r["analysis"]) for r in rows]


def _effects(con, where: str, params) -> list[Effect]:
    rows = _rows(con, f"""
        SELECT x.source, x.measure, ea.title AS experimental, ca.title AS control, x.value_text, x.lower, x.upper,
               x.ci_level, x.p_value, pop.label AS population, {_ANALYSIS_SQL} AS analysis, x.row_label,
               ps.locator, x.passage_id
        FROM graph.effect x
        LEFT JOIN graph.arm ea ON ea.arm_id = x.experimental_arm
        LEFT JOIN graph.arm ca ON ca.arm_id = x.control_arm
        LEFT JOIN graph.population pop ON pop.population_id = x.population_id
        LEFT JOIN graph.analysis an ON an.analysis_id = x.analysis_id
        JOIN graph.passage ps ON ps.passage_id = x.passage_id
        WHERE {where}
        ORDER BY CASE x.source WHEN 'ctgov' THEN 0 WHEN 'fda_label' THEN 1 WHEN 'ema_smpc' THEN 2 ELSE 3 END,
                 pop.label NULLS FIRST, x.measure, ea.title""", params)
    return [Effect(r["source"], r["measure"], r["experimental"], r["control"], r["value_text"] or "", r["lower"],
                   r["upper"], r["ci_level"], r["p_value"], r["population"], r["analysis"], r["row_label"],
                   r["locator"], r["passage_id"]) for r in rows]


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
    rows = _rows(con, """
        SELECT l.source, l.trial_id, t.acronym, te.level, l.row_label, a.title AS arm,
               l.value_text AS label_value, l.estimate, l.value_num AS label_num, c.value_num AS registry_num,
               la.kind AS label_analysis_kind, la.label AS label_analysis, ca.data_cutoff AS registry_cutoff,
               ca.kind AS registry_analysis_kind,
               CASE WHEN registry_pct IS NOT NULL AND c.value_num <> registry_pct
                    THEN printf('%s/%d (%.1f%%)', c.value_text, c.n, registry_pct)
                    WHEN scale <> 1 THEN printf('%s %s', c.value_text, c.unit)
                    ELSE c.value_text END AS registry_value,
               CASE WHEN l.estimate IS NOT NULL AND l.value_num IS NULL AND regexp_matches(l.value_text, '^(NR|NE)\\b')
                    THEN c.value_num IS NULL  -- not reached in both
                    ELSE abs(l.value_num - ref) <= CASE WHEN is_pct THEN greatest(half_unit, ?) ELSE half_unit END + 1e-9
               END AS agrees,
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
        LEFT JOIN graph.analysis la ON la.analysis_id = l.analysis_id
        LEFT JOIN graph.analysis ca ON ca.analysis_id = c.analysis_id
        WHERE l.source IN ('fda_label', 'ema_smpc', 'publication')
          -- Oncology statistics are compared like with like: a median with a
          -- median, a response rate with a proportion, in the same population.
          -- Event counts have no registry counterpart.
          AND (l.estimate IS NULL OR c.estimate = l.estimate
               OR (l.estimate = 'km_landmark' AND c.estimate = 'proportion'))
          AND (l.population_id IS NULL OR c.population_id IS NULL OR l.population_id = c.population_id)
          -- A registry that posts percentages of participants (at week 8, 16,
          -- ...) has nothing to say about a median time in days.
          AND NOT (contains(lower(coalesce(c.unit, '')), 'percent') AND l.unit IS DISTINCT FROM '%'
                   AND NOT regexp_matches(l.value_text || ' ' || l.row_label, '%|proportion|percent|responder', 'i'))
        -- Several registry values for one endpoint and arm (one per week):
        -- the label's value is compared with the closest.
        QUALIFY row_number() OVER (PARTITION BY l.result_id ORDER BY abs(l.value_num - ref) NULLS LAST) = 1
        ORDER BY agrees, l.source, l.trial_id, te.level, l.row_label, a.title""", (tolerance,))
    for r in rows:
        r["reason"] = None if r["agrees"] or r["estimate"] is None else _why_differs(r)
    return rows


def _why_differs(r: dict) -> str:
    """Why an oncology number differs from the registry's, as far as the two
    sources say: a median not yet reached at the label's data cut, or two
    different data cuts. "unexplained" when neither says."""
    label_cut = r.get("label_analysis_kind")
    reg_cut = f"cut-off {r['registry_cutoff']}" if r.get("registry_cutoff") else None
    src = {"fda_label": "label", "ema_smpc": "SmPC", "publication": "abstract"}.get(r.get("source"), "source")
    if r.get("label_num") is None and r.get("registry_num") is not None:
        return f"not reached at the {src}'s data cut; the registry reports one{f' ({reg_cut})' if reg_cut else ''}"
    if r.get("label_num") is not None and r.get("registry_num") is None:
        return f"the registry reports not reached (an earlier data cut than the {src}'s)"
    if label_cut and label_cut != "not_stated" or reg_cut:
        return (f"different data cuts: {src} {label_cut if label_cut and label_cut != 'not_stated' else 'not stated'}, "
                f"registry {reg_cut or 'not stated'}")
    return "unexplained"


def crosscheck_effects(con) -> list[dict]:
    """Every label or SmPC comparison (hazard ratio, difference) placed on a
    registered endpoint, beside the registry's analysis of the same measure
    on that endpoint, in the same population. Agrees to the label's own
    rounding on the estimate; a difference carries the reason the sources
    give for it (two data cuts) or "unexplained"."""
    rows = _rows(con, """
        SELECT l.source, l.trial_id, t.acronym, te.level, l.row_label, l.measure,
               ea.title AS experimental, ca.title AS control, l.value_text AS label_value,
               c.value_text || coalesce(' (' || c.lower::VARCHAR || ', ' || c.upper::VARCHAR || ')', '') AS registry_value,
               l.value AS label_num, c.value AS registry_num,
               abs(l.value - c.value) <= 0.5 / power(10, length(coalesce(
                   regexp_extract(l.value_text, '-?\\d+(?:\\.(\\d+))?', 1), ''))) + 1e-9 AS agrees,
               la.kind AS label_analysis_kind, ra.data_cutoff AS registry_cutoff,
               pl.locator AS label_locator, pc.locator AS registry_locator
        FROM graph.effect l
        JOIN graph.effect c ON c.trial_endpoint_id = l.trial_endpoint_id AND c.source = 'ctgov'
             AND c.measure = l.measure
             AND (l.population_id IS NULL OR c.population_id IS NULL OR l.population_id = c.population_id)
        JOIN graph.trial t ON t.trial_id = l.trial_id
        JOIN graph.trial_endpoint te ON te.trial_endpoint_id = l.trial_endpoint_id
        LEFT JOIN graph.arm ea ON ea.arm_id = l.experimental_arm
        LEFT JOIN graph.arm ca ON ca.arm_id = l.control_arm
        LEFT JOIN graph.analysis la ON la.analysis_id = l.analysis_id
        LEFT JOIN graph.analysis ra ON ra.analysis_id = c.analysis_id
        JOIN graph.passage pl ON pl.passage_id = l.passage_id
        JOIN graph.passage pc ON pc.passage_id = c.passage_id
        WHERE l.source IN ('fda_label', 'ema_smpc', 'publication') AND l.value IS NOT NULL
        -- Several registry analyses of one endpoint (two doses, two
        -- populations): the label's estimate is compared with the closest.
        QUALIFY row_number() OVER (PARTITION BY l.effect_id ORDER BY abs(l.value - c.value) NULLS LAST) = 1
        ORDER BY agrees, l.source, l.trial_id, te.level, l.row_label""")
    for r in rows:
        r["reason"] = None if r["agrees"] else (_elsewhere(con, r) or _why_differs(r))
    return rows


def _elsewhere(con, r: dict) -> str | None:
    """A registry analysis of the same trial and measure that agrees with the
    label, on another registered endpoint: the label's comparison was placed
    on the wrong one of two near-identical endpoints (POSEIDON registers OS
    for each experimental arm)."""
    hit = con.execute("""
        SELECT te.registered_text FROM graph.effect c
        JOIN graph.trial_endpoint te ON te.trial_endpoint_id = c.trial_endpoint_id
        WHERE c.trial_id = ? AND c.source = 'ctgov' AND c.measure = ? AND abs(c.value - ?) < 0.0051
        LIMIT 1""", [r["trial_id"], r["measure"], r["label_num"]]).fetchone()
    return f"the registry's matching analysis is on another registered endpoint: {hit[0]}" if hit else None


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
           "ema_medicines_report": "approval", "guidance": "guidance"}
SEARCH_GROUPS = ("regulator", "label", "registry", "publication", "approval", "guidance")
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
    group: str          # regulator | label | registry | publication | approval | guidance
    document: str
    url: str | None
    locator: str
    text: str
    products: list[str]
    match: str = "keyword"  # keyword | semantic | both: which search found it


class Hits(list):
    """Search hits, best first, with the mode that ran and why, when it is
    not the one asked for."""
    mode: str = "keyword"
    note: str | None = None


SEARCH_MODES = ("auto", "hybrid", "semantic", "keyword")
RRF_K = 60       # reciprocal rank fusion: score = sum of 1 / (RRF_K + rank)
FUSE_DEPTH = 100  # how far down each list fusion looks


@dataclass
class _Doc:
    pid: str
    body: str
    locator: str
    group: str
    title: str
    url: str | None
    products: list[str]
    tf: Counter
    length: int


@dataclass
class _Corpus:
    docs: list[_Doc]
    by_id: dict[str, _Doc]
    df: Counter
    avg: float


_CORPUS: dict[tuple, _Corpus] = {}


def _corpus(con) -> _Corpus:
    """Every passage with its document and products, tokenised for BM25; kept
    per database file and build, so the MCP server tokenises once."""
    path = con.execute("SELECT path FROM duckdb_databases() WHERE database_name = current_database()").fetchone()
    key = (path[0] if path else None, _built_at(con))
    if key[0] and key in _CORPUS:
        return _CORPUS[key]
    has_dp = con.execute("""SELECT count(*) FROM information_schema.tables
                            WHERE table_schema = 'graph' AND table_name = 'document_product'""").fetchone()[0]
    rows = con.execute(f"""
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
            JOIN graph.product p ON p.product_id = t.src_id
            {"UNION SELECT dp.doc_id, p.name FROM graph.document_product dp JOIN graph.product p USING (product_id)"
             if has_dp else ""})
        SELECT ps.passage_id, ps.text, ps.locator, d.kind, d.title, d.url,
               list(DISTINCT dp.name ORDER BY dp.name) FILTER (WHERE dp.name IS NOT NULL) AS products
        FROM graph.passage ps JOIN graph.document d USING (doc_id)
        LEFT JOIN doc_product dp USING (doc_id)
        GROUP BY ALL ORDER BY ps.passage_id""").fetchall()
    docs = []
    df: Counter = Counter()
    for pid, body, locator, kind, title, url, products in rows:
        tf = Counter(_tokens(f"{title} {body}"))
        df.update(tf.keys())
        docs.append(_Doc(pid, body, locator, _GROUPS.get(kind, "regulator"), title, url, products or [], tf,
                         sum(tf.values())))
    corpus = _Corpus(docs, {d.pid: d for d in docs}, df, sum(d.length for d in docs) / max(len(docs), 1))
    if key[0]:
        _CORPUS.clear()
        _CORPUS[key] = corpus
    return corpus


def _keyword(corpus: _Corpus, text: str, keep) -> list[tuple[_Doc, float]]:
    """BM25 over the passages `keep` accepts, best first."""
    terms = list(dict.fromkeys(_tokens(text)))
    n = len(corpus.docs)
    k1, b = 1.2, 0.75
    idf = {t: math.log(1 + (n - corpus.df[t] + 0.5) / (corpus.df[t] + 0.5)) for t in terms if corpus.df[t]}
    scored = []
    for d in corpus.docs:
        score = 0.0
        for t, w in idf.items():
            f = d.tf.get(t, 0)
            if f:
                score += w * f * (k1 + 1) / (f + k1 * (1 - b + b * d.length / corpus.avg))
        if score > 0 and keep(d):
            scored.append((d, score))
    scored.sort(key=lambda x: (-x[1], x[0].pid))
    return scored


def _distinct(ranked: list[tuple[_Doc, float]]) -> list[tuple[_Doc, float]]:
    """The first of passages with the same text (a title is a passage of the
    PubMed record and of the abstract; an SmPC repeats its tables for each
    presentation)."""
    seen: set[str] = set()
    out = []
    for d, s in ranked:
        k = " ".join(d.body.lower().split())
        if k not in seen:
            seen.add(k)
            out.append((d, s))
    return out


def _semantic(con, corpus: _Corpus, text: str, keep, depth: int) -> list[tuple[_Doc, float]]:
    """Passages nearest the question's embedding, best first. Raises
    vectors.EmbedError when the model can't be loaded."""
    from . import vectors

    embedder = vectors.query_embedder(con)
    vec = embedder.query(text)
    out = []
    for pid, sim in vectors.nearest(con, vec, k=depth if depth else 200):
        d = corpus.by_id.get(pid)
        if d is not None and keep(d):
            out.append((d, float(sim)))
    return out


def search(con, text: str, *, limit: int = 10, group: str | None = None, product: str | None = None,
           mode: str = "auto") -> Hits:
    """Search every passage in the database, best first: label and SmPC
    text, the regulator reports' paragraphs, registry records, abstracts.

    keyword   BM25 over the words, in Python (no extension to download)
    semantic  cosine similarity of embeddings (vectors.py), for wording that
              differs from the documents'
    hybrid    both, fused by reciprocal rank: a passage high in either list
              ranks high
    auto      hybrid when the database has embeddings and the model loads,
              else keyword (the result's `note` says why)
    """
    if mode not in SEARCH_MODES:
        raise ValueError(f"mode must be one of {', '.join(SEARCH_MODES)}")
    from . import vectors

    out = Hits()
    corpus = _corpus(con)
    want_product = product.lower() if product else None
    if want_product:
        names = {r[0].lower(): r[1] for r in con.execute("SELECT inn, name FROM graph.product").fetchall()}
        want_product = names.get(want_product, product).lower()

    def keep(d: _Doc) -> bool:
        return (not group or d.group == group) and (
            not want_product or want_product in [p.lower() for p in d.products])

    use_vectors = mode in ("auto", "hybrid", "semantic")
    if use_vectors and not vectors.has_embeddings(con):
        if mode != "auto":
            out.note = "this database has no embeddings (built with DESIGNER_EMBED_MODEL=none?); keyword search used"
        use_vectors = False
    semantic: list[tuple[_Doc, float]] = []
    if use_vectors:
        filtered = bool(group or want_product)
        try:
            semantic = _distinct(_semantic(con, corpus, text, keep,
                                           depth=5000 if filtered else 2 * max(FUSE_DEPTH, limit)))
        except vectors.EmbedError as exc:
            out.note = f"semantic search unavailable ({exc}); keyword search used"
            use_vectors = False
    if not use_vectors:
        mode = "keyword"
    elif mode == "auto":
        mode = "hybrid"
    out.mode = mode

    def hit(d: _Doc, score: float, match: str) -> Hit:
        return Hit(d.pid, round(score, 4), d.group, d.title, d.url, d.locator, d.body, d.products, match)

    if mode == "semantic":
        out.extend(hit(d, s, "semantic") for d, s in semantic[:limit])
        return out
    keyword = _distinct(_keyword(corpus, text, keep))
    if mode == "keyword":
        out.extend(hit(d, s, "keyword") for d, s in keyword[:limit])
        return out
    fused: dict[str, float] = {}
    found: dict[str, set] = {}
    for name, ranked in (("keyword", keyword[:FUSE_DEPTH]), ("semantic", semantic[:FUSE_DEPTH])):
        for rank, (d, _s) in enumerate(ranked, start=1):
            fused[d.pid] = fused.get(d.pid, 0.0) + 1 / (RRF_K + rank)
            found.setdefault(d.pid, set()).add(name)
    best = sorted(fused, key=lambda pid: (-fused[pid], pid))[:limit]
    out.extend(hit(corpus.by_id[pid], fused[pid] * 100, "both" if len(found[pid]) == 2 else next(iter(found[pid])))
               for pid in best)
    return out


def guidance(con, indication: str, question: str | None = None, *, limit: int = 8, mode: str = "auto") -> dict:
    """The FDA guidances and EMA guidelines that apply to an indication (its
    own, its therapeutic area's, and statistics guidance that applies to
    every trial), and, given a question, their passages that answer it best."""
    ind = resolve_indication(con, indication)
    docs = _rows(con, """
        SELECT d.title, json_extract_string(e.attrs, '$.agency') AS agency,
               json_extract_string(e.attrs, '$.status') AS status, d.effective_date AS date,
               d.version AS reference, json_extract_string(e.attrs, '$.about') AS about, d.url,
               e.passage_id
        FROM graph.edge e JOIN graph.document d ON d.doc_id = e.src_id
        WHERE e.rel = 'GUIDANCE_FOR' AND e.dst_id = ?
        ORDER BY agency DESC, date DESC""", (ind,))
    out = {"indication": ind, "documents": docs, "built_at": _built_at(con)}
    if not docs:
        out["note"] = ("no guidance indexed for this indication; say what you know of it as general knowledge, "
                       "not as a cited source")
        return out
    if question:
        titles = {d["title"] for d in docs}
        hits = search(con, question, limit=max(200, limit), group="guidance", mode=mode)
        out["passages"] = [{"passage_id": h.passage_id, "document": h.document, "locator": h.locator,
                            "text": h.text} for h in hits if h.document in titles][:limit]
        out["search_mode"] = hits.mode
    return out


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
