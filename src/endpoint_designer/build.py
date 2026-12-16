"""Build the graph database from the cache. Never touches the network.

    cache/ ──parse──> entities ──conform──> endpoints ──link──> graph.* tables

Every edge is written with the passage that supports it; `Graph.edge`
refuses one without.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import duckdb
from clinical_endpoints.conform.threshold import parse_threshold_components

from . import __version__
from .cache import Cache, CacheEntry
from .conform import Conformer
from .parse import ctgov as ctgov_parse
from .parse import label as label_parse
from .parse import regulatory
from .schema import DDL
from .scope import ProductScope, Scope
from .sources.fetch import label_key, scope_trial_ids


def hid(*parts) -> str:
    return hashlib.md5("\x1f".join("" if p is None else str(p) for p in parts).encode()).hexdigest()[:16]


class Graph:
    """Row writer with in-memory de-duplication by primary key."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, dict]] = {}
        self.edges: dict[tuple, dict] = {}

    def add(self, table: str, key: str, **row) -> str:
        self.rows.setdefault(table, {}).setdefault(key, row)
        return key

    def edge(self, src_type, src_id, rel, dst_type, dst_id, *, passage_id, method, confidence=1.0, attrs=None):
        if not passage_id:
            raise ValueError(f"edge {src_type}:{src_id} -{rel}-> {dst_type}:{dst_id} has no evidence passage")
        k = (src_type, src_id, rel, dst_type, dst_id)
        self.edges.setdefault(k, dict(
            src_type=src_type, src_id=src_id, rel=rel, dst_type=dst_type, dst_id=dst_id,
            passage_id=passage_id, method=method, confidence=confidence,
            attrs=json.dumps(attrs, sort_keys=True) if attrs else None,
        ))

    def document(self, entry: CacheEntry | None, *, kind, source, title, url=None, version=None, effective_date=None,
                 key=None) -> str:
        doc_id = hid("doc", source, key or (entry.key if entry else url))
        return self.add("document", doc_id, doc_id=doc_id, kind=kind, source=source, title=title,
                        url=url or (entry.url if entry else None), version=version, effective_date=effective_date,
                        fetched_at=entry.fetched_at if entry else None, sha256=entry.sha256 if entry else None,
                        cache_path=str(entry.path) if entry else None)

    def passage(self, doc_id, kind, locator, text) -> str:
        pid = hid("passage", doc_id, locator)
        return self.add("passage", pid, passage_id=pid, doc_id=doc_id, kind=kind, locator=locator, text=text)


# ── linking helpers ───────────────────────────────────────────────────────

_NUM_TOKEN = re.compile(r"(?<![A-Za-z])(\d+(?:\.\d+)?)")


def number_tokens(text: str, drop: set[str] = frozenset()) -> set[str]:
    return {t.rstrip("0").rstrip(".") if "." in t else t for t in _NUM_TOKEN.findall(text or "")} - drop


def arm_key(title: str, brand: str, inn: str) -> set[str]:
    t = title.lower().replace(brand.lower(), inn.lower())
    t = re.sub(r"\(?\s*n\s*=\s*\d+\s*\)?", " ", t)
    return set(re.findall(r"[a-z0-9]+(?:\.\d+)?", t))


def arm_role(title: str) -> str:
    t = title.lower()
    if "difference" in t or " vs" in t:
        return "difference"
    if "placebo" in t:
        return "placebo"
    return "experimental"


def _timepoint_value(tp_json: str | None) -> str | None:
    try:
        tp = json.loads(tp_json) if tp_json else None
    except ValueError:
        return None
    return str(tp.get("value")) if isinstance(tp, dict) and tp.get("value") is not None else None


# ── the build ─────────────────────────────────────────────────────────────


def build(scope: Scope, cache: Cache, db_path: Path, log=lambda _m: None) -> dict[str, int]:
    db_path = Path(db_path)
    tmp = db_path.with_suffix(".building.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    con.execute(DDL)
    conformer = Conformer(con)
    g = Graph()

    ind_id = g.add("indication", scope.indication_id, indication_id=scope.indication_id, label=scope.indication_label)
    trials_by_product = scope_trial_ids(cache, scope)
    ema_xlsx = cache.entry("ema", "medicines_report", "xlsx")
    ema_rows = {m.name.lower(): m for m in regulatory.ema_medicines(
        ema_xlsx.path.read_bytes(), {p.ema_name for p in scope.products})}

    for p in scope.products:
        log(f"{p.product}: label, Drugs@FDA, EMA")
        product_id = g.add("product", hid("product", p.inn), product_id=hid("product", p.inn),
                           name=p.product, inn=p.inn, drug_class_id=p.drug_class_id)
        label_entry = cache.entry("openfda_label", label_key(p), "json")
        label = json.loads(label_entry.path.read_text())["results"][0]
        parsed = label_parse.parse_label(label)
        _fda(g, cache, p, product_id, label, label_entry, parsed, scope, ind_id)
        ema = ema_rows.get(p.ema_name.lower())
        if ema:
            _ema(g, ema, ema_xlsx, product_id, scope, ind_id)

        for nct in trials_by_product.get(p.inn, []):
            log(f"{p.product}: trial {nct}")
            _trial(g, cache, conformer, nct, scope, ind_id)
        _label_results(g, conformer, p, label_entry, parsed, scope)

    _write(con, g)
    con.execute("INSERT INTO graph.meta VALUES (?, ?), (?, ?), (?, ?)", [
        "built_at", datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope", scope.name,
        "designer_version", __version__,
    ])
    counts = {t: con.execute(f"SELECT count(*) FROM graph.{t}").fetchone()[0]
              for t in ("document", "passage", "trial", "trial_endpoint", "result", "edge", "publication")}
    con.close()
    tmp.replace(db_path)
    Path(str(tmp) + ".wal").unlink(missing_ok=True)
    return counts


def _fda(g: Graph, cache: Cache, p: ProductScope, product_id, label, label_entry, parsed, scope, ind_id):
    apps = label.get("openfda", {}).get("application_number", [])
    label_doc = g.document(label_entry, kind="fda_label", source="openfda_label",
                           title=f"{p.fda_brand} prescribing information",
                           version=label.get("version"), effective_date=label.get("effective_time"),
                           key=label.get("set_id"))
    for app in apps:
        entry = cache.entry("openfda_drugsfda", app, "json")
        drugsfda = json.loads(entry.path.read_text())
        subs = regulatory.fda_submissions(drugsfda)
        doc = g.document(entry, kind="drugsfda_record", source="openfda_drugsfda", title=f"Drugs@FDA {app}", key=app)
        app_id = g.add("application", hid("application", "FDA", app), application_id=hid("application", "FDA", app),
                       agency="FDA", number=app, holder=subs[0].sponsor if subs else None, product_id=product_id)
        g.edge("product", product_id, "HAS_APPLICATION", "application", app_id, method="registry_api",
               passage_id=g.passage(doc, "structured", "results[0].application_number", app))
        g.edge("application", app_id, "HAS_DOCUMENT", "document", label_doc, method="registry_api",
               passage_id=g.passage(label_doc, "structured", "openfda.application_number", app))
        curated = {(s.submission_type, s.submission_number): s for s in p.fda_submissions}
        for i, s in enumerate(subs):
            c = curated.get((s.submission_type, s.submission_number))
            if c is None:
                continue
            dec_id = hid("decision", app, s.submission_type, s.submission_number)
            kind = "approval" if s.submission_type == "ORIG" else "efficacy_supplement"
            g.add("decision", dec_id, decision_id=dec_id, application_id=app_id, agency="FDA", kind=kind,
                  submission=f"{s.submission_type} {s.submission_number}", status=s.status,
                  action_date=s.action_date, population=c.population)
            text = (f"{app} {s.submission_type} {s.submission_number} {s.class_description or ''} "
                    f"status {s.status} on {s.action_date}")
            pid = g.passage(doc, "structured", f"results[0].submissions[{i}]", text)
            g.edge("application", app_id, "DECIDED", "decision", dec_id, method="registry_api", passage_id=pid)
            g.edge("decision", dec_id, "FOR_INDICATION", "indication", ind_id, method="curated", passage_id=pid,
                   attrs={"population": c.population})
            for dtype, url in s.docs:
                d = g.document(None, kind={"Letter": "approval_letter", "Review": "review"}.get(dtype, dtype.lower()),
                               source="accessdata", title=f"{app} {s.submission_type}{s.submission_number} {dtype}",
                               url=url, key=url)
                g.edge("decision", dec_id, "HAS_DOCUMENT", "document", d, method="registry_api", passage_id=pid)

    for sec in parsed.sections_for(scope.indication_terms):
        pid = g.passage(label_doc, "prose", f"clinical_studies §{sec.number}", f"{sec.number} {sec.heading}")
        g.edge("document", label_doc, "COVERS", "indication", ind_id, method="structured_parse", passage_id=pid,
               attrs={"section": sec.number})
    sec_numbers = {s.number for s in parsed.sections_for(scope.indication_terms)}
    for c in parsed.citations:
        if c.section not in sec_numbers:
            continue
        pid = g.passage(label_doc, "prose", f"clinical_studies §{c.section} chars {c.sentence_start}+",
                        c.sentence)
        g.edge("document", label_doc, "CITES", "trial", c.nct_id, method="label_citation", passage_id=pid,
               attrs={"section": c.section, "acronym": c.acronym})


def _ema(g: Graph, m: regulatory.EmaMedicine, entry: CacheEntry, product_id, scope: Scope, ind_id):
    doc = g.document(entry, kind="ema_medicines_report", source="ema", title="EMA medicines report",
                     key="medicines_report")
    app_id = g.add("application", hid("application", "EMA", m.product_number),
                   application_id=hid("application", "EMA", m.product_number), agency="EMA",
                   number=m.product_number, holder=m.holder, product_id=product_id)
    row_pid = g.passage(doc, "structured", f"row {m.row}",
                        f"{m.name} {m.product_number} {m.inn} {m.status}; authorised {m.authorisation_date}")
    g.edge("product", product_id, "HAS_APPLICATION", "application", app_id, method="registry_api", passage_id=row_pid)
    if m.url:
        epar = g.document(None, kind="epar_page", source="ema", title=f"{m.name} EPAR", url=m.url, key=m.url)
        g.edge("application", app_id, "HAS_DOCUMENT", "document", epar, method="registry_api", passage_id=row_pid)
    dec_id = hid("decision", m.product_number, "MA")
    g.add("decision", dec_id, decision_id=dec_id, application_id=app_id, agency="EMA",
          kind="marketing_authorisation", submission=None, status=m.status,
          action_date=m.authorisation_date, population=None)
    g.edge("application", app_id, "DECIDED", "decision", dec_id, method="registry_api", passage_id=row_pid)
    for i, sentence in enumerate(regulatory.indication_passages(m.indication, scope.indication_terms)):
        pid = g.passage(doc, "prose", f"row {m.row} · Therapeutic indication · sentence {i + 1}", sentence)
        g.edge("application", app_id, "INDICATED_FOR", "indication", ind_id, method="structured_parse",
               passage_id=pid)


def _trial(g: Graph, cache: Cache, conformer: "Conformer", nct: str, scope: Scope, ind_id):
    entry = cache.entry("ctgov", nct, "json")
    st = ctgov_parse.parse_study(json.loads(entry.path.read_text()))
    doc = g.document(entry, kind="registry_record", source="ctgov", title=f"{nct} {st.brief_title}",
                     version=st.last_update, url=f"https://clinicaltrials.gov/study/{nct}", key=nct)
    g.add("trial", nct, trial_id=nct, acronym=st.acronym, title=st.brief_title, phases=",".join(st.phases),
          status=st.status, enrollment=st.enrollment, sponsor=st.sponsor, start_date=st.start_date,
          completion_date=st.completion_date, has_results=st.has_results)
    cond_pid = g.passage(doc, "structured", "protocolSection.conditionsModule.conditions", "; ".join(st.conditions))
    if any(t.lower() in c.lower() for c in st.conditions for t in scope.indication_terms):
        g.edge("trial", nct, "STUDIES", "indication", ind_id, method="registry_api", passage_id=cond_pid)

    # Registered endpoints, conformed.
    by_title: dict[str, str] = {}
    for o in st.outcomes:
        te_id = _trial_endpoint(g, conformer, doc, nct, o.level, o.measure, o.description, o.time_frame,
                                o.locator, scope)
        by_title.setdefault(_norm(o.measure), te_id)

    # Posted results. A results outcome is matched to its registered outcome by title.
    level_of = {"PRIMARY": "primary", "SECONDARY": "secondary"}
    for r in st.results:
        te_id = by_title.get(_norm(r.title))
        if te_id is None:
            te_id = _trial_endpoint(g, conformer, doc, nct, level_of.get(r.outcome_type, "other"), r.title, None,
                                    r.time_frame, f"resultsSection.outcomeMeasuresModule.outcomeMeasures[{r.outcome_index}]",
                                    scope)
            by_title[_norm(r.title)] = te_id
        arm_id = g.add("arm", hid("arm", nct, _norm(r.group_title)), arm_id=hid("arm", nct, _norm(r.group_title)),
                       trial_id=nct, title=r.group_title, role=arm_role(r.group_title))
        g.edge("trial", nct, "HAS_ARM", "arm", arm_id, method="registry_api",
               passage_id=g.passage(doc, "structured", f"resultsSection…groups[{r.group_id}]", r.group_title))
        text = f"{r.title} | {r.group_title} | {r.category + ' | ' if r.category else ''}{r.value_text} {r.unit or ''}".strip()
        pid = g.passage(doc, "structured", r.locator, text)
        rid = hid("result", "ctgov", nct, r.locator)
        g.add("result", rid, result_id=rid, trial_id=nct, trial_endpoint_id=te_id, arm_id=arm_id, source="ctgov",
              row_label=r.category, statistic=r.param_type, value_text=r.value_text, value_num=r.value_num,
              unit=r.unit, n=r.n, lower=r.lower, upper=r.upper, passage_id=pid, link_method="registry_api",
              link_confidence=1.0)
        g.edge("trial", nct, "REPORTS", "result", rid, method="registry_api", passage_id=pid)

    # Publications: PubMed's [si] links plus the registry's own references.
    ref_types = {pmid: rtype for pmid, rtype, _ in st.references}
    if cache.has("pubmed", f"esummary_{nct}", "json"):
        s_entry = cache.entry("pubmed", f"esummary_{nct}", "json")
        summ = json.loads(s_entry.path.read_text()).get("result", {})
        for pmid in summ.get("uids", []):
            rec = summ.get(pmid, {})
            pdoc = g.document(None, kind="publication_record", source="pubmed", title=rec.get("title"),
                              url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", key=pmid)
            g.add("publication", pmid, pmid=pmid, title=rec.get("title"), journal=rec.get("source"),
                  pub_date=rec.get("pubdate"), doc_id=pdoc)
            pid = g.passage(pdoc, "structured", "esummary.title", rec.get("title") or pmid)
            g.edge("publication", pmid, "ABOUT_TRIAL", "trial", nct,
                   method="registry_reference" if pmid in ref_types else "pubmed_si",
                   passage_id=pid, attrs={"registry_reference_type": ref_types.get(pmid)})


def _trial_endpoint(g, conformer, doc, nct, level, measure, description, time_frame, locator, scope) -> str:
    endpoint_id = conformer.endpoint(g, nct, level, measure, description, time_frame, scope.ta_id)
    te_id = hid("trial_endpoint", nct, level, measure, time_frame)
    pid = g.passage(doc, "structured", locator, f"{measure} [{time_frame or 'no time frame'}]")
    g.add("trial_endpoint", te_id, trial_endpoint_id=te_id, trial_id=nct, endpoint_id=endpoint_id, level=level,
          registered_text=measure, description=description, time_frame=time_frame, passage_id=pid)
    g.edge("trial", nct, "HAS_ENDPOINT", "trial_endpoint", te_id, method="registry_api", passage_id=pid,
           attrs={"level": level})
    return te_id


_COMPARATORS = {"≥": " ge ", "≤": " le ", ">=": " ge ", "<=": " le ", ">": " gt ", "<": " lt "}


def _norm(s: str | None) -> str:
    """Identity key for titles: case and punctuation ignored, but not
    comparators, so "<30 kg" and "≥30 kg" stay different arms."""
    s = (s or "").lower()
    for k, v in _COMPARATORS.items():
        s = s.replace(k, v)
    return re.sub(r"[^a-z0-9]", "", s)


def _label_results(g: Graph, conformer: "Conformer", p: ProductScope, label_entry, parsed, scope: Scope):
    """Label table values, placed on a trial, an arm and (where unambiguous) a
    registered endpoint, so they sit beside the registry's numbers."""
    label_doc = hid("doc", "openfda_label", json.loads(label_entry.path.read_text())["results"][0].get("set_id"))
    secs = {s.number for s in parsed.sections_for(scope.indication_terms)}
    acronyms: dict[str, str] = {}
    for c in parsed.citations:
        if c.section in secs and c.acronym:
            acronyms.setdefault(c.acronym, c.nct_id)
    trial_eps = g.rows.get("trial_endpoint", {})
    endpoints = g.rows.get("endpoint", {})
    arms = g.rows.get("arm", {})

    for table in parsed.tables:
        if table.number is None or parsed.table_sections.get(table.number) not in secs:
            continue
        for v in label_parse.table_values(table, parsed.table_sections.get(table.number)):
            nct, trial_header = label_parse.trial_for_column(v.column_path, v.caption, acronyms)
            if nct is None or nct not in g.rows.get("trial", {}):
                continue
            arm_name, subgroup, header_n = label_parse.column_arm(v.column_path, trial_header)
            pid = g.passage(label_doc, "table_cell", v.locator,
                            f"{v.caption} | {v.row_label} | {' / '.join(v.column_path)} | {v.value_text}")
            if v.row_label.lower().startswith("number of"):
                continue  # the N row: carried on each value as `n` instead
            arm_id = _label_arm(g, arms, nct, arm_name, subgroup, p)
            # Endpoint: conform the row (timepoint from the caption), then
            # the trial's registered endpoint with the same measurement and
            # timepoint whose numbers (75 in EASI-75, 0 and 1 in IGA 0/1)
            # include the row's.
            te_id, method, conf = _place_on_endpoint(conformer, g, nct, v, trial_eps, endpoints, scope)
            n = header_n or _label_n(table, v)
            rid = hid("result", "fda_label", label_doc, v.locator)
            g.add("result", rid, result_id=rid, trial_id=nct, trial_endpoint_id=te_id, arm_id=arm_id,
                  source="fda_label", row_label=v.row_label, statistic="label_table", value_text=v.value_text,
                  value_num=v.value_num, unit=v.unit, n=n, lower=None, upper=None, passage_id=pid,
                  link_method=method, link_confidence=conf)
            g.edge("document", label_doc, "REPORTS", "result", rid, method="structured_parse", passage_id=pid,
                   attrs={"table": v.table_number})


def _label_arm(g: Graph, arms: dict, nct: str, arm_name: str, subgroup: str | None, p: ProductScope) -> str:
    """The registry results group a label column reports on, or a label-only
    arm. A column for a subgroup ("<30 kg") is never merged into the whole arm,
    and neither is a "Difference vs. placebo" column."""
    role = arm_role(arm_name)
    if role != "difference" and subgroup is None:
        want = arm_key(arm_name, p.fda_brand, p.inn)
        best, best_score = None, 0.0
        for a in arms.values():
            if a["trial_id"] != nct or a["role"] == "difference":
                continue
            have = arm_key(a["title"], p.fda_brand, p.inn)
            score = len(want & have) / max(1, len(want | have))
            if score > best_score:
                best, best_score = a, score
        if best is not None and best_score >= 0.5:
            return best["arm_id"]
    title = f"{arm_name} [{subgroup}]" if subgroup else arm_name
    arm_id = hid("arm", nct, _norm(title))
    return g.add("arm", arm_id, arm_id=arm_id, trial_id=nct, title=title, role=role)


def _label_n(table, v) -> int | None:
    for other in label_parse.table_values(table, None):
        if other.column_path == v.column_path and other.row_label.lower().startswith("number of"):
            return int(other.value_num) if other.value_num is not None else None
    return None


def _criterion(components) -> frozenset:
    """The comparable part of a responder criterion: (kind, comparator, value)."""
    if isinstance(components, str):
        components = json.loads(components)
    out = set()
    for c in components or []:
        c = c if isinstance(c, dict) else c.as_dict()
        out.add((c["kind"], c["comparator"], c["value"]))
    return frozenset(out)


def _place_on_endpoint(conformer, g, nct, v, trial_eps, endpoints, scope):
    row = conformer.conform(nct, "label", v.row_label, None, v.caption, scope.ta_id)
    measurement = getattr(row, "measurement_id", None)
    if not measurement:
        return None, "unplaced:no_measurement", 0.0
    # The timepoint comes from the caption ("... at Week 16"), never the row:
    # "≥4-point improvement" is not week 4. A caption naming two weeks
    # ("at Week 16 and 52") cannot place a value on either.
    weeks = set(re.findall(r"\bWeeks?\s+(\d+)", f"{v.row_group or ''} {v.caption}"))
    if len(weeks) != 1:
        return None, "unplaced:no_single_timepoint", 0.0
    tp = weeks.pop()
    drop = {tp} if tp else set()
    want = number_tokens(v.row_label, drop)
    # "Peak Pruritus NRS (≥4-point improvement)" fits the ≥4-point responder
    # better than "Time to ≥4-point reduction": same numbers, different criterion.
    want_criterion = _criterion(parse_threshold_components(v.row_label))
    scored = []
    for te in trial_eps.values():
        if te["trial_id"] != nct:
            continue
        ep = endpoints.get(te["endpoint_id"], {})
        if ep.get("measurement_id") != measurement:
            continue
        if _timepoint_value(ep.get("timepoint")) != tp:
            continue
        have = number_tokens(te["registered_text"], drop)
        if not want <= have:
            continue
        criterion_differs = bool(want_criterion) and want_criterion != _criterion(ep.get("threshold_components"))
        scored.append((criterion_differs, len(have - want), te["level"] != "primary", te["trial_endpoint_id"]))
    if not scored:
        return None, "unplaced:no_registered_match", 0.0
    scored.sort()
    if len(scored) > 1 and scored[0][:3] == scored[1][:3]:
        return None, "unplaced:ambiguous", 0.0
    return scored[0][3], "measurement+timepoint+threshold", 0.9 if len(scored) == 1 else 0.7


def _write(con, g: Graph) -> None:
    for table, rows in g.rows.items():
        if not rows:
            continue
        cols = list(next(iter(rows.values())).keys())
        con.executemany(
            f"INSERT INTO graph.{table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            [[r.get(c) for c in cols] for r in rows.values()],
        )
    if g.edges:
        cols = list(next(iter(g.edges.values())).keys())
        con.executemany(
            f"INSERT INTO graph.edge ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            [[e[c] for c in cols] for e in g.edges.values()],
        )
