"""The tools behind the endpoint selection workflow (docs/AGENT.md).

A person who knows an indication and a drug class, and perhaps a candidate
primary endpoint, wants to choose and specify the endpoint: which endpoints are
on the table, what the precedent says about each, what numbers to plan with,
and how a draft design compares. `query.py` answers "who used this endpoint";
these answer the steps around it:

    resolve_brief       the brief's words as standard terms (indication, class, endpoint)
    landscape           every primary endpoint in an indication, grouped and ranked: the candidates
    describe_endpoint   what the vocabulary knows about a measurement: range, MCID, variants
    planning_numbers    placebo and active results per trial, their spread, a sample-size sketch
    check_design        a draft endpoint and design, dimension by dimension, against precedent

Each is deterministic and read-only, and every fact carries the passage_id it
comes from, so a model can judge and write while the evidence stays checkable.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict

from . import query
from .query import NotFound, _rows

# ── terms ──────────────────────────────────────────────────────────────────


def resolve_class(con, text: str) -> dict:
    """A drug class for what a person typed: an id ("il13_inhibitor"), a
    synonym ("anti-IL-13", "JAK inhibitor") or a word of its label."""
    t = text.strip().lower().replace("_", " ")
    tid = text.strip().lower()
    rows = _rows(con, """
        SELECT id, label, kind, parent, definition FROM vocab.drug_classes
        WHERE lower(id) = ? OR lower(label) = ?
           OR id IN (SELECT term_id FROM vocab.synonyms WHERE dimension = 'drug_class' AND lower(synonym) = ?)
        ORDER BY lower(id) = ? DESC, id""", (tid, t, t, tid))
    if not rows:
        rows = _rows(con, """
            SELECT id, label, kind, parent, definition FROM vocab.drug_classes
            WHERE kind = 'mechanism' AND (contains(lower(label), ?) OR id IN (
                  SELECT term_id FROM vocab.synonyms WHERE dimension = 'drug_class' AND contains(lower(synonym), ?)))
            ORDER BY precedence""", (t, t))
    if not rows:
        # "anti-IL-13 antibody", "an oral JAK inhibitor": the longest label or synonym inside the words.
        rows = _rows(con, """
            SELECT c.id, c.label, c.kind, c.parent, c.definition, c.precedence, max(length(n.name)) AS hit
            FROM vocab.drug_classes c
            JOIN (SELECT id, lower(label) AS name FROM vocab.drug_classes
                  UNION ALL SELECT term_id, lower(synonym) FROM vocab.synonyms WHERE dimension = 'drug_class') n
              ON n.id = c.id
            WHERE c.kind = 'mechanism' AND length(n.name) > 3 AND contains(?, n.name)
            GROUP BY ALL ORDER BY hit DESC, c.precedence""", (t,))
        for r in rows:
            r.pop("hit", None)
            r.pop("precedence", None)
    if not rows:
        # A target named on its own: "PD-1 antibody", "IL-5 biologic", "IL-4Ra antibody".
        for target in re.findall(r"\b((?:il|pd|ox|pde)-?\d+[a-z]*|pd-?l1|tslp|jak|kras|egfr)\b", t):
            key = re.sub(r"[^a-z0-9]", "", target)
            key = re.sub(r"(ra|r|l)$", "", key) if key.startswith("il") else key
            rows = _rows(con, """
                SELECT id, label, kind, parent, definition FROM vocab.drug_classes
                WHERE kind = 'mechanism' AND (regexp_replace(id, '[^a-z0-9]', '', 'g') LIKE ? || 'inhibitor'
                      OR regexp_replace(id, '[^a-z0-9]', '', 'g') LIKE ? || '%')
                ORDER BY regexp_replace(id, '[^a-z0-9]', '', 'g') = ? || 'inhibitor' DESC, precedence""",
                (key, key, key))
            if rows:
                break
    if not rows:
        raise NotFound(f"no drug class matches {text!r}")
    return rows[0]


def resolve_indication(con, text: str) -> str:
    """`query.resolve_indication`, and also an indication named inside longer words ("moderate to severe atopic
    dermatitis", "COPD with type 2 inflammation", "metastatic NSCLC")."""
    try:
        return query.resolve_indication(con, text)
    except NotFound:
        t = text.lower()
        for iid, label in con.execute("SELECT indication_id, label FROM graph.indication WHERE parent_id IS NULL "
                                      "ORDER BY length(label) DESC").fetchall():
            short = "".join(w[0] for w in re.findall(r"[a-z]+", label.lower()) if w not in ("of", "the"))
            if label.lower() in t or iid.replace("_", " ") in t or re.search(rf"\b{re.escape(iid)}\b", t) \
                    or (len(short) >= 3 and re.search(rf"\b{short}\b", t)):
                return iid
        raise


def class_tiers(con, class_id: str) -> dict[str, list[str]]:
    """The class ids that count as the same class (it and its children) and as
    the same family (its parent and all the parent's children)."""
    cls = _rows(con, "SELECT id, parent FROM vocab.drug_classes")
    children = defaultdict(list)
    parent_of = {}
    for c in cls:
        parent_of[c["id"]] = c["parent"]
        if c["parent"]:
            children[c["parent"]].append(c["id"])
    same = [class_id, *children.get(class_id, [])]
    top = parent_of.get(class_id) or class_id
    family = sorted({top, *children.get(top, []), *same})
    return {"same_class": same, "same_family": family}


def _tier(product_class: str | None, tiers: dict[str, list[str]] | None) -> str | None:
    if tiers is None:
        return None
    if product_class in tiers["same_class"]:
        return "same_class"
    if product_class in tiers["same_family"]:
        return "same_family"
    return "other"


def conform_text(con, endpoint: str, timepoint: str | None = None, ta_id: str | None = None) -> dict:
    """A draft endpoint in words, conformed with the knowledge base's engine
    against the vocabulary stored in this database."""
    import dataclasses

    from clinical_endpoints.conform.pipeline import ConformedEndpoint, conform_row
    from clinical_endpoints.conform.rules import load_rules

    res = conform_row(load_rules(con), dict(nct_id="draft", outcome_type="primary", measure=endpoint,
                                            description=None, time_frame=timepoint, population=None), ta_id=ta_id)
    d = dataclasses.asdict(res)
    if not isinstance(res, ConformedEndpoint):
        return {"status": "review", "reason": d.get("reason"), "text": endpoint}
    tp = json.loads(d["timepoint_extracted"]) if d.get("timepoint_extracted") else None
    comps = json.loads(d["threshold_components"]) if d.get("threshold_components") else []
    out = {
        "status": "conformed", "text": endpoint,
        "measurement_id": d["measurement_id"], "form_id": d["form_id"], "derivation_id": d.get("derivation_id"),
        "reference_id": d.get("reference_id"), "direction_id": d.get("direction_id"),
        "named_endpoint_id": d.get("named_endpoint_id"), "event_id": d.get("event_id"),
        "response_criteria": d.get("response_criteria_id"), "assessor": d.get("assessor_id"),
        "week": _week(tp), "timepoint": tp,
        "criterion": criterion_signature(comps) or None, "threshold_components": comps,
    }
    return {k: v for k, v in out.items() if v not in (None, [], "not_stated") or k in ("status", "text")}


def _week(tp) -> str | None:
    """A timepoint's value in weeks, as the graph's precedent filter takes it."""
    if not isinstance(tp, dict) or tp.get("value") in (None, ""):
        return None
    unit = str(tp.get("unit") or "").lower()
    if unit.startswith("week") or unit == "":
        return str(tp["value"])
    try:
        v = float(tp["value"])
    except (TypeError, ValueError):
        return None
    if unit.startswith("month"):
        return f"{v * 52 / 12:g}"
    if unit.startswith("day"):
        return f"{v / 7:g}"
    if unit.startswith("year"):
        return f"{v * 52:g}"
    return None


_SYMBOL = {">=": "≥", "<=": "≤", ">": ">", "<": "<", "=": "="}


def criterion_signature(components: list[dict]) -> str:
    """A responder criterion in canonical words, ignoring how it was written
    and which way the sponsor said improvement goes: "score ≤1 and change ≥2"."""
    parts = []
    for c in components or []:
        v = c.get("value")
        num = f"{v:g}" if isinstance(v, (int, float)) else str(v)
        cmp = _SYMBOL.get(c.get("comparator"), c.get("comparator") or "")
        if c.get("kind") == "absolute":
            parts.append(f"score {cmp}{num}")
        elif c.get("kind") == "percent_change":
            parts.append(f"{cmp}{num}% improvement")
        else:
            parts.append(f"change {cmp}{num}")
    return " and ".join(sorted(parts))


def resolve_brief(con, indication: str, drug_class: str | None = None, endpoint: str | None = None,
                  timepoint: str | None = None) -> dict:
    """Step 2: the brief's words as the database's terms, with what could not be resolved said plainly."""
    out: dict = {"built_at": query._built_at(con)}
    unresolved = []
    ind_id = None
    try:
        ind_id = resolve_indication(con, indication)
        row = _rows(con, "SELECT indication_id, label, ncit_code FROM graph.indication WHERE indication_id = ?",
                    (ind_id,))[0]
        out["indication"] = {k: v for k, v in row.items() if v is not None}
    except NotFound as exc:
        unresolved.append({"indication": indication, "why": exc.args[0]})
    products = _products(con, ind_id) if ind_id else []
    if drug_class:
        try:
            cls = resolve_class(con, drug_class)
            tiers = class_tiers(con, cls["id"])
            for p in products:
                p["tier"] = _tier(p["drug_class_id"], tiers)
            same = [p["product"] for p in products if p["tier"] == "same_class"]
            family = [p["product"] for p in products if p["tier"] == "same_family"]
            out["drug_class"] = {**{k: v for k, v in cls.items() if v is not None}, **tiers,
                                 "products_same_class": same, "products_same_family": family,
                                 "precedent_level": "same_class" if same else "same_family" if family
                                 else "indication"}
            if not same:
                out["drug_class"]["note"] = (
                    "No product of this class is in the database for this indication; "
                    + ("the nearest precedent is the parent family." if family
                       else "precedent comes from the whole indication."))
        except NotFound as exc:
            unresolved.append({"drug_class": drug_class, "why": exc.args[0]})
    if endpoint:
        c = conform_text(con, endpoint, timepoint)
        out["endpoint"] = c
        if c["status"] != "conformed":
            unresolved.append({"endpoint": endpoint, "why": c.get("reason") or "not conformed"})
        elif c.get("measurement_id"):
            m = _rows(con, "SELECT label, concept FROM vocab.measurements WHERE id = ?", (c["measurement_id"],))
            if m:
                c["measurement_label"] = m[0]["label"]
                c["same_concept"] = [r[0] for r in con.execute(
                    "SELECT id FROM vocab.measurements WHERE concept = ? ORDER BY id", (m[0]["concept"],)).fetchall()]
    if products:
        out["products_in_indication"] = products
    out["unresolved"] = unresolved
    return out


def _products(con, indication_id: str) -> list[dict]:
    rows = _rows(con, f"""
        WITH {query._STATUS_CTE}
        SELECT DISTINCT p.name AS product, p.inn, p.drug_class_id, p.development, fda.actions AS fda, ema.actions AS ema
        FROM graph.edge tested
        JOIN graph.product p ON p.product_id = tested.src_id
        JOIN graph.edge studies ON studies.src_type = 'trial' AND studies.src_id = tested.dst_id
                               AND studies.rel = 'STUDIES' AND studies.dst_id = ?
        LEFT JOIN status fda ON fda.product_id = p.product_id AND fda.agency = 'FDA' AND fda.indication_id = ?
        LEFT JOIN status ema ON ema.product_id = p.product_id AND ema.agency = 'EMA' AND ema.indication_id = ?
        WHERE tested.rel = 'TESTED_IN'
        ORDER BY p.name""", (indication_id, indication_id, indication_id))
    return [{k: v for k, v in r.items() if v is not None or k == "drug_class_id"} for r in rows]


def precedent_by_class(con, measurement: str, drug_class: str, **kw) -> tuple[query.Precedent, str, dict]:
    """`query.precedent` for one drug class, falling back to its family (the
    parent class and its children), then to every class, and saying which:
    a class with no precedent of its own still has its neighbours'."""
    cls = resolve_class(con, drug_class)
    tiers = class_tiers(con, cls["id"])
    for level in ("same_class", "same_family"):
        p = query.precedent(con, measurement, drug_classes=tiers[level], **kw)
        if p.rows:
            return p, level, {"id": cls["id"], "label": cls["label"], **tiers}
    return query.precedent(con, measurement, **kw), "all_classes", {"id": cls["id"], "label": cls["label"], **tiers}


# ── the landscape ──────────────────────────────────────────────────────────

_NOT_EFFICACY = ("safety", "pharmacokinetic", "pharmacodynamic", "immunogenicity")


def _endpoint_rows(con, indication_id: str) -> list[dict]:
    """Every registered endpoint of every trial in the indication, with its
    product, class, conformed dimensions, design and evidence."""
    rows = _rows(con, f"""
        WITH {query._STATUS_CTE}
        SELECT t.trial_id, t.acronym, t.phases, t.enrollment, t.control, t.background, t.design_passage_id,
               t.start_date, p.name AS product, p.inn, p.drug_class_id, p.development,
               fda.actions AS fda, ema.actions AS ema,
               te.trial_endpoint_id, te.level, te.registered_text, te.time_frame, te.passage_id,
               ep.measurement_id, ep.form_id, ep.named_endpoint_id, ep.threshold_components, ep.timepoint,
               ep.response_criteria, ep.assessor, m.concept, m.label AS measurement_label, m.domain,
               EXISTS (SELECT 1 FROM graph.edge c JOIN graph.document d ON d.doc_id = c.src_id
                       WHERE c.rel = 'CITES' AND c.dst_id = t.trial_id AND d.kind = 'fda_label') AS fda_label_cites,
               EXISTS (SELECT 1 FROM graph.result r WHERE r.trial_endpoint_id = te.trial_endpoint_id
                       AND r.source = 'fda_label') AS fda_label_reports,
               EXISTS (SELECT 1 FROM graph.result r WHERE r.trial_endpoint_id = te.trial_endpoint_id
                       AND r.source = 'ema_smpc') AS smpc_reports
        FROM graph.edge tested
        JOIN graph.product p ON p.product_id = tested.src_id
        JOIN graph.trial t ON t.trial_id = tested.dst_id
        JOIN graph.edge studies ON studies.src_type = 'trial' AND studies.src_id = t.trial_id
                               AND studies.rel = 'STUDIES' AND studies.dst_id = ?
        JOIN graph.trial_endpoint te ON te.trial_id = t.trial_id
        JOIN graph.endpoint ep USING (endpoint_id)
        LEFT JOIN vocab.measurements m ON m.id = ep.measurement_id
        LEFT JOIN status fda ON fda.product_id = p.product_id AND fda.agency = 'FDA' AND fda.indication_id = ?
        LEFT JOIN status ema ON ema.product_id = p.product_id AND ema.agency = 'EMA' AND ema.indication_id = ?
        WHERE tested.rel = 'TESTED_IN' AND ep.conform_status = 'conformed'
        ORDER BY t.trial_id, te.level, te.registered_text""", (indication_id, indication_id, indication_id))
    for r in rows:
        tp = json.loads(r["timepoint"]) if r["timepoint"] else None
        r["week"] = _week(tp)
        r["criterion"] = criterion_signature(json.loads(r["threshold_components"]) if r["threshold_components"]
                                             else []) or None
    return rows


def _family_key(r: dict) -> tuple:
    return (r["named_endpoint_id"] or r["concept"] or r["measurement_id"], r["form_id"])


def _family_name(key: tuple, measurement_labels: set[str]) -> str:
    named, form = key
    what = named.upper() if named and len(named) <= 4 else " / ".join(sorted(measurement_labels)) or named
    return f"{what}: {(form or '').replace('_', ' ')}"


def landscape(con, indication: str, drug_class: str | None = None, *, include_secondary: bool = True,
              phase3_only: bool = False, limit: int = 12) -> dict:
    """Step 3: every endpoint used as primary in an indication, grouped into
    candidate families (same concept and form, so IGA and vIGA-AD go
    together), ranked by how much regulatory precedent stands behind each."""
    ind = resolve_indication(con, indication)
    tiers = class_tiers(con, resolve_class(con, drug_class)["id"]) if drug_class else None
    rows = [r for r in _endpoint_rows(con, ind) if (r["domain"] or "efficacy") not in _NOT_EFFICACY
            and r["form_id"] not in ("descriptive", "not_stated", "auc_over_time")]
    if phase3_only:
        rows = [r for r in rows if "PHASE3" in (r["phases"] or "")]
    primary_keys = {_family_key(r) for r in rows if r["level"] == "primary"}
    fams: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if _family_key(r) in primary_keys and (r["level"] == "primary" or include_secondary):
            fams[_family_key(r)].append(r)
    out = []
    for key, rs in fams.items():
        prim = [r for r in rs if r["level"] == "primary"]
        prim_trials = {r["trial_id"] for r in prim}
        sec_trials = {r["trial_id"] for r in rs if r["level"] == "secondary"} - prim_trials
        ids = sorted({r["measurement_id"] for r in rs if r["measurement_id"]})
        fam = {
            "family": _family_name(key, {r["measurement_label"] for r in prim if r["measurement_label"]}),
            "measurement_ids": ids, "named_endpoint_id": key[0] if prim and prim[0]["named_endpoint_id"] else None,
            "form_id": key[1],
            "primary_in_trials": len(prim_trials),
            "key_secondary_in_trials": len(sec_trials),
            "products": sorted({r["product"] for r in prim}),
            "fda_label_reports_it_for": sorted({_tname(r) for r in prim if r["fda_label_reports"]}),
            "eu_smpc_reports_it_for": sorted({_tname(r) for r in prim if r["smpc_reports"]}),
            "timepoints_weeks": _counts(r["week"] for r in _one_per_trial(prim)),
            "criteria": _counts(r["criterion"] for r in _one_per_trial(prim) if r["criterion"]),
            "variants": _counts(r["measurement_id"] for r in _one_per_trial(prim)),
            "trials": [_trial_line(r, tiers) for r in _one_per_trial(prim)],
        }
        if tiers is not None:
            fam["same_class_trials"] = sorted({_tname(r) for r in prim if _tier(r["drug_class_id"], tiers) == "same_class"})
            fam["same_family_trials"] = sorted({_tname(r) for r in prim
                                                if _tier(r["drug_class_id"], tiers) == "same_family"})
        said = query.comments(con, measurement_ids=ids or None,
                              named_endpoint_ids=[key[0]] if fam["named_endpoint_id"] else None)
        said = [c for c in said if c.product in {r["product"] for r in rs}]
        if said:
            fam["regulator_comments"] = {"stances": dict(Counter(c.stance for c in said)),
                                         "examples": [_comment(c) for c in _pick_comments(said)]}
        out.append(fam)
    out.sort(key=lambda f: (-len(f["fda_label_reports_it_for"]) - len(f["eu_smpc_reports_it_for"]),
                            -f["primary_in_trials"], -len(f.get("same_class_trials", [])), f["family"]))
    result = {"indication": ind, "built_at": query._built_at(con), "candidates": out[:limit],
              "candidates_not_shown": max(0, len(out) - limit) or None,
              "how_to_read": "primary_in_trials counts trials that registered the family as a primary endpoint; "
                             "fda_label_reports_it_for / eu_smpc_reports_it_for name the trials whose label or "
                             "SmPC gives numbers for it (regulator-reviewed); timepoints_weeks and criteria count "
                             "trials; each trial line has the registered wording's passage_id."}
    if drug_class:
        result["drug_class"] = tiers
    return {k: v for k, v in result.items() if v is not None}


def _tname(r: dict) -> str:
    return r["acronym"] or r["trial_id"]


def _one_per_trial(rows: list[dict]) -> list[dict]:
    """A trial that registered several endpoints in one family (two weeks, two
    thresholds) counts once, by its first registered one."""
    seen, out = set(), []
    for r in rows:
        tid = r.get("trial_id") or r.get("nct")
        if tid not in seen:
            seen.add(tid)
            out.append(r)
    return out


def _counts(values) -> dict:
    c = Counter(v if v is not None else "not stated" for v in values)
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0]))))


def _trial_line(r: dict, tiers) -> dict:
    line = {"trial": _tname(r), "nct": r["trial_id"], "product": r["product"], "class": r["drug_class_id"],
            "week": r["week"], "criterion": r["criterion"], "measurement": r["measurement_id"],
            "control": r["control"], "registered": r["registered_text"][:160],
            "passage_id": r["passage_id"]}
    if r["development"]:
        line["development"] = r["development"]
    bg = json.loads(r["background"]) if r["background"] else []
    if bg:
        line["background"] = bg
    if tiers is not None:
        line["tier"] = _tier(r["drug_class_id"], tiers)
    return {k: v for k, v in line.items() if v is not None}


def _pick_comments(said: list) -> list:
    """Concerns first, then requested changes, then acceptances: what a design team must answer."""
    order = {"concern": 0, "requested_change": 1, "accepted": 2, "neutral": 3}
    return sorted(said, key=lambda c: (order.get(c.stance, 9), c.product))[:4]


def _comment(c) -> dict:
    return {k: v for k, v in {"product": c.product, "agency": c.agency, "stance": c.stance, "trial": c.trial,
                              "quote": (c.quote[:300] + "…") if len(c.quote) > 300 else c.quote,
                              "document": c.document, "locator": c.locator, "passage_id": c.passage_id}.items()
            if v is not None}


# ── what the vocabulary knows ──────────────────────────────────────────────


def describe_endpoint(con, measurement: str) -> dict:
    """Step 5: a measurement's definition, score range, minimal clinically
    important difference where the knowledge base records one, the variants
    that share its concept, and which trials in this database used each."""
    ids = query.resolve_measurements(con, measurement, same_concept=False)
    out = []
    for mid in query.resolve_measurements(con, ids[0], same_concept=True):
        m = _rows(con, """SELECT id, label, definition, concept, domain, default_direction, default_scale, mcid, notes
                          FROM vocab.measurements WHERE id = ?""", (mid,))[0]
        rng = _rows(con, "SELECT score_min, score_max FROM vocab.measurement_score_range WHERE measurement_id = ?",
                    (mid,))
        if rng:
            m["score_range"] = [rng[0]["score_min"], rng[0]["score_max"]]
        m["synonyms"] = [r[0] for r in con.execute(
            "SELECT synonym FROM vocab.synonyms WHERE dimension = 'measurement' AND term_id = ? ORDER BY synonym",
            (mid,)).fetchall()][:12]
        used = _rows(con, """
            SELECT DISTINCT coalesce(t.acronym, t.trial_id) AS trial, te.level
            FROM graph.trial_endpoint te JOIN graph.endpoint ep USING (endpoint_id)
            JOIN graph.trial t USING (trial_id)
            WHERE ep.measurement_id = ? ORDER BY te.level, trial""", (mid,))
        m["primary_in"] = [u["trial"] for u in used if u["level"] == "primary"]
        m["secondary_in"] = [u["trial"] for u in used if u["level"] == "secondary"]
        m["requested"] = mid in ids
        out.append({k: v for k, v in m.items() if v not in (None, [])})
    derivations = _rows(con, "SELECT id, label, definition FROM vocab.derivations ORDER BY id")
    return {"measurements": out,
            "derivations": [{k: v for k, v in d.items() if v} for d in derivations],
            "note": "Facts here are the knowledge base's vocabulary, not a regulator's view; an MCID is recorded only "
                    "where the vocabulary cites one. Derivations are how repeated readings become the endpoint's "
                    "value (trough, weekly mean of the worst daily score, confirmed)."}


# ── planning numbers ───────────────────────────────────────────────────────

_Z = {0.05: 1.959964, 0.025: 2.241403, 0.01: 2.575829}
_ZB = {0.8: 0.841621, 0.85: 1.036433, 0.9: 1.281552, 0.95: 1.644854}
_SOURCE_ORDER = ("ctgov", "fda_label", "ema_smpc", "publication")


def _percent(r: dict) -> float | None:
    unit = (r["unit"] or "").lower()
    if r["value_num"] is None:
        return None
    if "%" in unit or "percent" in unit or (r["value_text"] or "").strip().endswith("%"):
        return r["value_num"]
    if "participant" in unit and r["n"]:
        return 100.0 * r["value_num"] / r["n"]
    return None


def n_per_arm_proportions(p0: float, p1: float, alpha: float = 0.05, power: float = 0.9) -> int | None:
    """Per-arm sample size to compare two proportions (normal approximation,
    two-sided alpha, 1:1), before dropout. Proportions in [0, 1]."""
    if not (0 < p0 < 1 and 0 < p1 < 1) or p0 == p1:
        return None
    za, zb = _Z.get(alpha, 1.959964), _ZB.get(power, 1.281552)
    pbar = (p0 + p1) / 2
    n = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2 / (p1 - p0) ** 2
    return math.ceil(n)


def n_per_arm_means(delta: float, sd: float, alpha: float = 0.05, power: float = 0.9) -> int | None:
    """Per-arm sample size to compare two means (normal approximation, two-sided alpha, 1:1)."""
    if not delta or not sd or sd <= 0:
        return None
    za, zb = _Z.get(alpha, 1.959964), _ZB.get(power, 1.281552)
    return math.ceil(2 * (za + zb) ** 2 * sd ** 2 / delta ** 2)


def planning_numbers(con, measurement: str, indication: str | None = None, *, form: str | None = None,
                     week: str | None = None, criterion: str | None = None, drug_class: str | None = None,
                     primary_only: bool = False, alpha: float = 0.05, power: float = 0.9) -> dict:
    """Step 7: per trial, the comparator (placebo or control) and active arms' results on an endpoint, from the
    most precise source available (registry, then FDA label, EU SmPC, publication), with the spread across
    trials and a sample-size sketch from the medians. The sketch is a rough guide for discussion with a
    statistician, not a sample size."""
    levels = ("primary",) if primary_only else ("primary", "secondary")
    p = query.precedent(con, measurement, levels=levels, form=form, week=week, indication=indication)
    tiers = class_tiers(con, resolve_class(con, drug_class)["id"]) if drug_class else None
    want_criterion = criterion_signature(conform_text(con, criterion).get("threshold_components") or []) or None \
        if criterion else None
    te_rows = _rows(con, """
        SELECT te.trial_endpoint_id, te.trial_id, te.level, ep.form_id, ep.threshold_components, ep.timepoint,
               t.control, t.background
        FROM graph.trial_endpoint te JOIN graph.endpoint ep USING (endpoint_id) JOIN graph.trial t USING (trial_id)
        WHERE te.trial_endpoint_id IN (SELECT unnest(?))
        ORDER BY te.trial_id, te.level, te.registered_text""",
        ([te for te in _precedent_te_ids(con, p)],))
    trials = []
    for te in te_rows:
        comps = json.loads(te["threshold_components"]) if te["threshold_components"] else []
        if want_criterion and criterion_signature(comps) != want_criterion:
            continue
        rows = _rows(con, """
            SELECT r.source, a.title AS arm, a.role, r.value_text, r.value_num, r.unit, r.n, r.spread, r.dispersion,
                   r.statistic, r.passage_id, r.population_id, r.analysis_id
            FROM graph.result r JOIN graph.arm a USING (arm_id)
            WHERE r.trial_endpoint_id = ? AND a.role IN ('placebo', 'control', 'experimental')
              AND r.population_id IS NULL""", (te["trial_endpoint_id"],))
        if not rows:
            continue
        src = next((s for s in _SOURCE_ORDER if any(r["source"] == s for r in rows)), None)
        rows = [r for r in rows if r["source"] == src]
        kind = te["form_id"]
        arms = []
        scale = 1.0
        if kind != "responder_proportion" and _unit_key(_unit(rows)) == "mL":
            scale = 0.001  # FEV1 in millilitres, compared in litres
        for r in rows:
            v = _percent(r) if kind == "responder_proportion" else (
                r["value_num"] * scale if r["value_num"] is not None else None)
            if v is None:
                continue
            arm = {"arm": r["arm"], "role": r["role"], "value": round(v, 3), "n": r["n"],
                   "passage_id": r["passage_id"]}
            sd = _sd(r)
            if sd is not None and kind != "responder_proportion":
                arm["sd"] = round(sd * scale, 3)
            arms.append(arm)
        comparator = [a for a in arms if a["role"] in ("placebo", "control")]
        active = [a for a in arms if a["role"] == "experimental"]
        if not comparator or not active:
            continue
        meta = next(r for r in p.rows if r.nct_id == te["trial_id"])
        tp = json.loads(te["timepoint"]) if te["timepoint"] else None
        unit = "%" if kind == "responder_proportion" else ("L" if scale != 1.0 else _unit_key(_unit(rows)))
        bg = json.loads(te["background"]) if te["background"] else []
        line = {"trial": meta.acronym or meta.nct_id, "nct": meta.nct_id, "product": meta.product,
                "level": te["level"], "form": kind, "week": _week(tp),
                "criterion": criterion_signature(comps) or None, "unit": unit, "source": src,
                "control": te["control"], "background": bg or None,
                "comparator": comparator, "active": active}
        if tiers is not None:
            line["tier"] = _tier(meta.drug_class_id, tiers)
        trials.append({k: v for k, v in line.items() if v is not None})
    out = {"query": {"measurement": measurement, "indication": indication, "form": form, "week": week,
                     "criterion": want_criterion}, "trials": trials, "built_at": query._built_at(con)}
    forms = {t["form"] for t in trials}
    if want_criterion and not trials:
        seen = Counter(criterion_signature(json.loads(te["threshold_components"]) if te["threshold_components"]
                                           else []) or "none stated" for te in te_rows)
        out["note"] = (f"No trial's criterion reads {want_criterion!r}. Criteria on this endpoint: "
                       + ", ".join(f"{k} ({v})" for k, v in seen.most_common()) + ". Pass one of these, or none.")
        return out
    if len(forms) > 1:
        out["note"] = (f"These trials report {len(forms)} kinds of number ({', '.join(sorted(forms))}); pass form "
                       "to summarise one.")
        return out
    if trials:
        # One line per trial in the summary (its primary endpoint first, then the first registered), on the
        # unit most trials report in: FEV1 comes in litres and in millilitres.
        first = _one_per_trial(trials)
        units = Counter(t.get("unit") for t in first)
        unit = units.most_common(1)[0][0]
        used = [t for t in first if t.get("unit") == unit]
        out["summary"] = {"unit": unit, **_summary(used, forms.pop(), alpha, power, tiers)}
        if len(used) < len(first):
            out["summary"]["left_out"] = (f"{len(first) - len(used)} trial(s) report in another unit "
                                          f"({', '.join(str(u) for u in units if u != unit)})")
        if any(t.get("background") for t in used):
            out["summary"]["background_note"] = ("Some trials gave every arm a background therapy (listed per "
                                                 "trial); their comparator response is usually higher.")
    return out


def _unit_key(unit: str | None) -> str | None:
    """One spelling per unit: "Liters", "litres" and "L" are "L"; millilitres are "mL" (converted to L); an
    annual event rate, however worded, is "events per patient-year" (one requiring hospital stays apart)."""
    u = (unit or "").strip().lower()
    if u in ("l", "liter", "liters", "litre", "litres"):
        return "L"
    if u in ("ml", "milliliter", "milliliters", "millilitre", "millilitres"):
        return "mL"
    if re.search(r"\bper\s+(?:patient|participant)?[\s-]*years?\b", u) and "hosp" not in u:
        return "events per patient-year"  # "COPD exacerbations per patient per year", "per participant-year"
    return unit


def _unit(rows: list[dict]) -> str | None:
    units = Counter((r["unit"] or "").strip() or None for r in rows)
    return units.most_common(1)[0][0] if units else None


def _precedent_te_ids(con, p) -> list[str]:
    """trial_endpoint ids behind a Precedent's rows (PrecedentRow keeps the registered text, not the id)."""
    keys = [(r.nct_id, r.level, r.registered_text) for r in p.rows]
    if not keys:
        return []
    rows = con.execute("""
        SELECT trial_endpoint_id FROM graph.trial_endpoint
        WHERE (trial_id, level, registered_text) IN (SELECT unnest(?), unnest(?), unnest(?))""",
        ([k[0] for k in keys], [k[1] for k in keys], [k[2] for k in keys])).fetchall()
    return [r[0] for r in rows]


def _sd(r: dict) -> float | None:
    disp = (r["dispersion"] or "").lower()
    if r["spread"] is None:
        return None
    if disp.startswith("standard deviation"):
        return r["spread"]
    if disp.startswith("standard error") and r["n"]:
        return r["spread"] * math.sqrt(r["n"])
    return None


def _summary(trials: list[dict], form: str, alpha: float, power: float, tiers) -> dict:
    comp = [a["value"] for t in trials for a in t["comparator"][:1]]
    act = [a["value"] for t in trials for a in t["active"]]
    best = [max(a["value"] for a in t["active"]) if form != "event_rate" else min(a["value"] for a in t["active"])
            for t in trials]
    diff = [b - t["comparator"][0]["value"] for b, t in zip(best, trials)]
    s = {"trials": len(trials),
         "comparator": _spread(comp), "active_arms": _spread(act), "best_active_minus_comparator": _spread(diff)}
    if tiers is not None:
        same = [d for d, t in zip(diff, trials) if t.get("tier") == "same_class"]
        if same:
            s["best_active_minus_comparator_same_class"] = _spread(same)
    if form == "responder_proportion":
        p0, p1 = statistics.median(comp) / 100, (statistics.median(comp) + statistics.median(diff)) / 100
        s["sample_size_sketch"] = {
            "method": "two proportions, normal approximation, two-sided, 1:1, before dropout",
            "alpha": alpha, "power": power, "p_comparator": round(p0, 3), "p_active": round(p1, 3),
            "n_per_arm": n_per_arm_proportions(p0, p1, alpha, power),
            "n_per_arm_if_effect_is_the_smallest_seen": n_per_arm_proportions(
                p0, p0 + min(diff) / 100, alpha, power) if min(diff) > 0 else None}
    elif form in ("change_from_baseline", "percent_change_from_baseline", "value_at_timepoint"):
        sds = [a["sd"] for t in trials for a in t["comparator"] + t["active"] if "sd" in a]
        if sds:
            sd = statistics.median(sds)
            s["sample_size_sketch"] = {
                "method": "two means, normal approximation, two-sided, 1:1, before dropout",
                "alpha": alpha, "power": power, "delta": round(statistics.median(diff), 3), "sd": round(sd, 3),
                "n_per_arm": n_per_arm_means(statistics.median(diff), sd, alpha, power)}
        else:
            s["sample_size_sketch"] = {"n_per_arm": None, "why": "no standard deviation reported for these arms"}
    elif form == "event_rate":
        ratios = [b / t["comparator"][0]["value"] for b, t in zip(best, trials) if t["comparator"][0]["value"]]
        s["rate_ratio"] = _spread(ratios)
        s["sample_size_sketch"] = {"n_per_arm": None,
                                   "why": "event rates need a negative binomial calculation with the follow-up "
                                          "time and overdispersion; use the rates and ratios above as inputs"}
    return s


def _spread(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {}
    return {"min": round(min(xs), 2), "median": round(statistics.median(xs), 2), "max": round(max(xs), 2),
            "n": len(xs)}


# ── the design check ───────────────────────────────────────────────────────


def check_design(con, endpoint: str, indication: str, *, timepoint: str | None = None,
                 control: str | None = None, drug_class: str | None = None, primary_only: bool = True) -> dict:
    """Step 8: a draft primary endpoint (and, optionally, its timepoint and
    comparator) against every precedent trial that used the same family of
    endpoint, dimension by dimension: which trials match, which differ and how."""
    ind = resolve_indication(con, indication)
    oncology = con.execute("SELECT ncit_code IS NOT NULL FROM graph.indication WHERE indication_id = ?",
                           (ind,)).fetchone()[0]
    draft = conform_text(con, endpoint, timepoint, ta_id="oncology" if oncology else None)
    if draft["status"] != "conformed" or not draft.get("measurement_id"):
        raise NotFound(f"could not read {endpoint!r} as an endpoint ({draft.get('reason') or 'no measurement'}); "
                       "name the instrument and the threshold, e.g. 'IGA of 0 or 1 and a reduction of at least 2 "
                       "points'")
    tiers = class_tiers(con, resolve_class(con, drug_class)["id"]) if drug_class else None
    concept = _rows(con, "SELECT concept FROM vocab.measurements WHERE id = ?", (draft["measurement_id"],))
    concept = concept[0]["concept"] if concept else None
    key = (draft.get("named_endpoint_id") or concept or draft["measurement_id"], draft.get("form_id"))
    rows = [r for r in _endpoint_rows(con, ind) if _family_key(r) == key
            and (r["level"] == "primary" or not primary_only)]
    if not rows:
        same_concept = [r for r in _endpoint_rows(con, ind) if (r["named_endpoint_id"] or r["concept"]) == key[0]
                        and (r["level"] == "primary" or not primary_only)]
        return {"draft": draft, "indication": ind, "matches": 0,
                "note": "No precedent trial used this endpoint family"
                        + (f"; {len({r['trial_id'] for r in same_concept})} used the same measurement in another "
                           f"form ({', '.join(sorted({r['form_id'] for r in same_concept}))})" if same_concept else "")
                        + ". That is itself a finding: a novel primary endpoint needs its own justification."}
    by_trial = _one_per_trial(sorted(rows, key=lambda r: (r["trial_id"], r["level"] != "primary",
                                                          r["week"] != draft.get("week"))))
    want = {"measurement": draft["measurement_id"], "week": draft.get("week"), "criterion": draft.get("criterion"),
            "control": control}
    lines = []
    for r in by_trial:
        dims = {}
        dims["measurement"] = "matches" if r["measurement_id"] == want["measurement"] else (
            f"variant: {r['measurement_id']}")
        if want["week"]:
            dims["timepoint"] = "matches" if r["week"] == want["week"] else (
                f"week {r['week']}" if r["week"] else "not stated")
        if draft.get("form_id") == "responder_proportion":
            dims["criterion"] = _criterion_relation(want["criterion"], r["criterion"])
        for q in ("response_criteria", "assessor"):
            if draft.get(q):
                dims[q] = "matches" if r[q] == draft[q] else (r[q] or "not stated")
        if control:
            dims["control"] = "matches" if (r["control"] or "") == control or (
                control in ("placebo", "active") and (r["control"] or "") == "placebo_and_active") else (
                r["control"] or "not registered")
        line = {"trial": _tname(r), "nct": r["trial_id"], "product": r["product"], "level": r["level"],
                "dimensions": dims, "regulator": [s for s, ok in (("FDA label reports it", r["fda_label_reports"]),
                                                                  ("EU SmPC reports it", r["smpc_reports"])) if ok],
                "registered": r["registered_text"][:200], "passage_id": r["passage_id"]}
        bg = json.loads(r["background"]) if r["background"] else []
        if bg:
            line["background"] = bg
        if r["design_passage_id"]:
            line["design_passage_id"] = r["design_passage_id"]
        if tiers is not None:
            line["tier"] = _tier(r["drug_class_id"], tiers)
        lines.append(line)
    summary = {}
    for dim in ("measurement", "timepoint", "criterion", "response_criteria", "assessor", "control"):
        vals = [l["dimensions"][dim] for l in lines if dim in l["dimensions"]]
        if vals:
            summary[dim] = {"matches": sum(v == "matches" for v in vals), "of": len(vals),
                            "differences": _counts(v for v in vals if v != "matches")}
    full = [l["trial"] for l in lines if all(v == "matches" for v in l["dimensions"].values())]
    return {"draft": draft, "indication": ind, "matches": len(lines), "summary": summary,
            "trials_matching_every_dimension": full, "trials": lines, "built_at": query._built_at(con),
            "how_to_read": "Each precedent trial that used this endpoint family, with each dimension of the draft "
                           "as matches or how the trial differed. A difference is not an error: it is precedent "
                           "the draft departs from, to justify or to follow."}


def _criterion_relation(want: str | None, got: str | None) -> str:
    if want == got:
        return "matches"
    if not want:
        return f"precedent states {got}" if got else "matches"
    if not got:
        return "precedent states no criterion"
    w, g = set(want.split(" and ")), set(got.split(" and "))
    if g < w:
        return f"broader: {got} (no {' and '.join(sorted(w - g))})"
    if w < g:
        return f"narrower: {got} (adds {' and '.join(sorted(g - w))})"
    return f"differs: {got}"
