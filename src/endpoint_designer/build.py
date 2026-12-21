"""Build the graph database from the cache. Never touches the network.

    cache/ ──parse──> entities ──conform──> endpoints ──link──> graph.* tables

Every edge is written with the passage that supports it; `Graph.edge`
refuses one without.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import duckdb
from clinical_endpoints.conform.threshold import parse_threshold_components

from . import __version__, facets, lifecycle, spend, vectors
from . import chunks as chunk_text
from .cache import Cache, CacheEntry
from .comments import CommentReader, RegulatorDoc, regulator_docs
from .conform import Conformer
from .parse import abstract as abstract_parse
from .parse import ctgov as ctgov_parse
from .parse import label as label_parse
from .parse import oncology as onc
from .parse import regulator, regulatory
from .parse import smpc as smpc_parse
from .schema import DDL
from .scope import Guidance, ProductScope, Scope, guidance_for
from .publications import AbstractReader
from .sources.fetch import fda_applications, label_key, product_search_key, scope_trial_ids


def hid(*parts) -> str:
    return hashlib.md5("\x1f".join("" if p is None else str(p) for p in parts).encode()).hexdigest()[:16]


class Graph:
    """Row writer with in-memory de-duplication by primary key."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, dict]] = {}
        self.edges: dict[tuple, dict] = {}
        # Trial acronyms the label uses, for registry records that carry none.
        self.label_acronyms: dict[str, str] = {}
        # Registered upper age limit per trial, to tell an age subgroup table
        # from a whole trial.
        self.max_age: dict[str, float | None] = {}
        self.trial_names: dict[str, list[str]] = {}  # NCT -> names an SmPC may use for it
        self.titles: dict[str, tuple[str, ...]] = {}  # NCT -> registered titles, to find a trial a regulator quotes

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


_FREQUENCY = (
    (r"\bevery other week\b|\bevery 2 weeks\b|\bonce every two weeks\b", "q2w"),
    (r"\bevery 4 weeks\b|\bevery four weeks\b", "q4w"),
    (r"\bonce (a )?weekly\b|\bevery week\b|\bweekly\b", "qw"),
    (r"\bonce (a )?daily\b", "qd"),
)


def arm_key(title: str, brand: str | None, inn: str) -> set[str]:
    t = title.lower()
    if brand:
        t = t.replace(brand.lower(), inn.lower())
    for pattern, short in _FREQUENCY:
        t = re.sub(pattern, short, t)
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


def build(scope: Scope | Sequence[Scope], cache: Cache, db_path: Path, log=lambda _m: None, *,
          offline: bool = False, model: str | None = None, estimate: spend.Estimate | None = None,
          step: Callable[[str, int], None] = lambda _d, _n: None) -> dict[str, int]:
    """Build the graph from the cache, for one scope or several (one per
    indication) in the same database. `model` names the model that reads
    regulator prose (default: DESIGNER_LLM_* settings, else the rules
    baseline); `offline` also means no model calls, only cached answers.
    With `estimate`, the model calls the build would make are counted into it
    and none is made; nothing is embedded and `db_path` is left as it was.
    Inside `spend.metering`, every call is held to the meter's budget.
    `step(what, total)` is told as each of the build's `total` steps starts
    (one per product, then the closing ones), for a progress bar."""
    scopes = [scope] if isinstance(scope, Scope) else list(scope)
    total = sum(len(sc.products) for sc in scopes) + 4
    db_path = Path(db_path)
    tmp = db_path.with_suffix(".building.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    con.execute(DDL)
    conformer = Conformer(con)
    g = Graph()
    pdfs = PdfWork(cache, scopes)
    reader = CommentReader(cache, offline=offline, model=model, log=log, estimate=estimate)
    log(f"regulator comments: {reader.describe()}")
    abstracts = AbstractReader(cache, offline=offline, model=model, log=log, estimate=estimate)
    log(f"publication abstracts: {abstracts.describe()}")
    meter = spend.active()
    if meter is not None and not offline and estimate is None:
        meter.check([reader.extract, reader.triage])  # a budget needs a price for every hosted model
    ema_xlsx = cache.entry("ema", "medicines_report", "xlsx")
    with pdfs:
        for sc in scopes:
            _build_scope(g, con, conformer, reader, cache, ema_xlsx, sc, log, abstracts, pdfs,
                         lambda what: step(what, total))
        step("full text of every document", total)
        _chunks(g, cache, scopes, log, pdfs)
        step("guidance", total)
        _guidance(g, cache, scopes, log, pdfs)

    if estimate is not None:  # counted, nothing to keep
        step("done", total - 2)
        con.close()
        tmp.unlink(missing_ok=True)
        Path(str(tmp) + ".wal").unlink(missing_ok=True)
        return {}
    step("writing the database", total)
    _write(con, g)
    step("search embeddings", total)
    vectors.embed_passages(con, cache, log=log, offline=offline)
    con.execute("INSERT INTO graph.meta VALUES (?, ?), (?, ?), (?, ?)", [
        "built_at", datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope", ",".join(sc.name for sc in scopes),
        "designer_version", __version__,
    ])
    tables = {t for (t,) in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'graph'").fetchall()}
    counts = {t: con.execute(f"SELECT count(*) FROM graph.{t}").fetchone()[0]
              for t in ("document", "passage", "embedding", "trial", "trial_endpoint", "result", "comment", "edge", "publication")
              if t in tables}
    ast = abstracts.stats
    log(f"publication abstracts: {ast.abstracts} read, {ast.values} values"
        + (f", {ast.dropped_quote} dropped (quote not in abstract)" if ast.dropped_quote else "")
        + (f", {ast.skipped_offline} skipped offline (no cached model answer)" if ast.skipped_offline else "")
        + (f", {ast.skipped_budget} not read (model calls stopped)" if ast.skipped_budget else ""))
    st = reader.stats
    if reader.triage is not None:
        log(f"regulator comments: triage ({reader.triage.describe()}) set aside {st.triaged_out} of "
            f"{st.candidates} candidate passages")
    if st.dropped_quote or st.skipped_offline:
        log(f"regulator comments: {st.dropped_quote} dropped (quote not in passage), "
            f"{st.skipped_offline} passages skipped offline (no cached model answer)")
    if st.skipped_budget:
        log(f"regulator comments: {st.skipped_budget} passages not read (model calls stopped)")
    con.close()
    tmp.replace(db_path)
    Path(str(tmp) + ".wal").unlink(missing_ok=True)
    return counts


def _build_scope(g: Graph, con, conformer: Conformer, reader: CommentReader, cache: Cache, ema_xlsx: CacheEntry,
                 scope: Scope, log, abstracts: AbstractReader, pdfs: PdfWork,
                 step: Callable[[str], None] = lambda _w: None) -> None:
    """One indication's products, trials, labels, SmPCs and regulator comments."""
    log(f"── {scope.indication_label}")
    ind_id = g.add("indication", scope.indication_id, indication_id=scope.indication_id, label=scope.indication_label,
                   ncit_code=scope.ncit_code)
    if scope.oncology:
        lifecycle.surrogates(g, cache, scope, ind_id)
    trials_by_product = scope_trial_ids(cache, scope)
    ema_rows = {m.name.lower(): m for m in regulatory.ema_medicines(
        ema_xlsx.path.read_bytes(), {p.ema_name for p in scope.products})}

    for p in scope.products:
        step(f"{scope.indication_label}: {p.product}")
        log(f"{p.product}: label, Drugs@FDA, EMA")
        product_id = g.add("product", hid("product", p.inn), product_id=hid("product", p.inn),
                           name=p.product, inn=p.inn, drug_class_id=p.drug_class_id, development=p.development)
        label = label_entry = parsed = None
        if p.fda_brand:
            label_entry = cache.entry("openfda_label", label_key(p), "json")
            label = json.loads(label_entry.path.read_text())["results"][0]
            parsed = label_parse.parse_label(label)
        label_doc = _fda(g, cache, p, product_id, label, label_entry, parsed, scope, ind_id)
        ema = ema_rows.get(p.ema_name.lower())
        if ema:
            _ema(g, ema, ema_xlsx, product_id, scope, ind_id)
            if p.smpc and cache.has("ema_pi", p.smpc_slug, "pdf"):
                _smpc_indication(g, p, cache.entry("ema_pi", p.smpc_slug, "pdf"), ema, scope, ind_id)

        for nct in trials_by_product.get(p.inn, []):
            log(f"{p.product}: trial {nct}")
            _trial(g, cache, conformer, nct, scope, ind_id, p, product_id)
        if scope.oncology:
            log(f"{p.product}: accelerated and conditional approvals")
            lifecycle.fda_accelerated(g, cache, p, scope, ind_id, label, label_doc,
                                      trials_by_product.get(p.inn, []))
            if ema and ema.conditional and p.smpc and cache.has("ema_pi", p.smpc_slug, "pdf"):
                lifecycle.ema_conditional(g, cache.entry("ema_pi", p.smpc_slug, "pdf"), p, ema,
                                          trials_by_product.get(p.inn, []))
        if parsed is not None:
            if scope.oncology:
                _onco_label_results(g, conformer, p, label_entry, parsed, scope)
            else:
                _label_results(g, conformer, p, label_entry, parsed, scope)
        if p.smpc and cache.has("ema_pi", p.smpc_slug, "pdf"):
            log(f"{p.product}: EU SmPC tables")
            _smpc_results(g, conformer, p, cache.entry("ema_pi", p.smpc_slug, "pdf"), scope,
                          pdfs.smpc_tables(p.smpc_slug, scope.indication_terms), product_id)
        log(f"{p.product}: publication abstracts")
        _publications(g, conformer, abstracts, cache, p, scope, trials_by_product.get(p.inn, []))
        for doc in regulator_docs(cache, p, scope):
            log(f"{p.product}: regulator comments in {doc.title}")
            _comments(g, con, reader, doc, pdfs.paragraphs(doc.entry.path), p, product_id, scope.oncology)
    if scope.oncology:
        facets.trial_facets(g, con, scope, sorted({n for ns in trials_by_product.values() for n in ns}))


def _smpc_indication(g: Graph, p: ProductScope, entry: CacheEntry, m: regulatory.EmaMedicine, scope: Scope, ind_id):
    """Section 4.1 of the current SmPC: the authorised indication, which the
    medicines report's indication column can lag by months."""
    sentences = smpc_parse.indication_sentences(entry.path.read_bytes(), scope.indication_terms)
    if not sentences:
        return
    doc = g.document(entry, kind="eu_smpc", source="ema_pi", title=f"{p.product} EU product information (SmPC)",
                     key=p.smpc_slug)
    app_id = hid("application", "EMA", m.product_number)
    for i, (page, sentence) in enumerate(sentences):
        pid = g.passage(doc, "prose", f"section 4.1 p.{page} · sentence {i + 1}", sentence)
        g.edge("application", app_id, "INDICATED_FOR", "indication", ind_id, method="structured_parse",
               passage_id=pid)


def _fda(g: Graph, cache: Cache, p: ProductScope, product_id, label, label_entry, parsed, scope, ind_id):
    label_apps = label.get("openfda", {}).get("application_number", []) if label else []
    label_doc = None
    if label is not None:
        label_doc = g.document(label_entry, kind="fda_label", source="openfda_label",
                               title=f"{p.fda_brand} prescribing information",
                               version=label.get("version"), effective_date=label.get("effective_time"),
                               key=label.get("set_id"))
    for app in fda_applications(cache, p):
        entry = cache.entry("openfda_drugsfda", app, "json")
        drugsfda = json.loads(entry.path.read_text())
        subs = regulatory.fda_submissions(drugsfda)
        doc = g.document(entry, kind="drugsfda_record", source="openfda_drugsfda", title=f"Drugs@FDA {app}", key=app)
        app_id = g.add("application", hid("application", "FDA", app), application_id=hid("application", "FDA", app),
                       agency="FDA", number=app, holder=subs[0].sponsor if subs else None, product_id=product_id)
        g.edge("product", product_id, "HAS_APPLICATION", "application", app_id, method="registry_api",
               passage_id=g.passage(doc, "structured", "results[0].application_number", app))
        if app in label_apps:
            g.edge("application", app_id, "HAS_DOCUMENT", "document", label_doc, method="registry_api",
                   passage_id=g.passage(label_doc, "structured", "openfda.application_number", app))
        curated = {(s.submission_type, s.submission_number): s for s in p.fda_submissions
                   if s.application in (None, app)}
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
            if c.facets is not None:
                _narrower_indication(g, scope, ind_id, dec_id, c, pid)
            for dtype, url in s.docs:
                d = g.document(None, kind={"Letter": "approval_letter", "Review": "review"}.get(dtype, dtype.lower()),
                               source="accessdata", title=f"{app} {s.submission_type}{s.submission_number} {dtype}",
                               url=url, key=url)
                g.edge("decision", dec_id, "HAS_DOCUMENT", "document", d, method="registry_api", passage_id=pid)

    if label is None:
        return label_doc
    for sec in scope.label_sections(parsed):
        pid = g.passage(label_doc, "prose", f"clinical_studies §{sec.number}", f"{sec.number} {sec.heading}")
        g.edge("document", label_doc, "COVERS", "indication", ind_id, method="structured_parse", passage_id=pid,
               attrs={"section": sec.number})
    sec_numbers = {s.number for s in scope.label_sections(parsed)}
    for c in parsed.citations:
        if c.section not in sec_numbers:
            continue
        pid = g.passage(label_doc, "prose", f"clinical_studies §{c.section} chars {c.sentence_start}+",
                        c.sentence)
        if c.acronym:
            g.label_acronyms.setdefault(c.nct_id, c.acronym)
        g.edge("document", label_doc, "CITES", "trial", c.nct_id, method="label_citation", passage_id=pid,
               attrs={"section": c.section, "acronym": c.acronym})
    return label_doc


def _narrower_indication(g: Graph, scope: Scope, ind_id: str, dec_id: str, c, pid: str) -> None:
    """Oncology: the setting, line, biomarker and combination an FDA action
    approved, as an indication under the scope's, and the trials it rests
    on. Curated (scope.py), with the Drugs@FDA submission as evidence."""
    f = c.facets
    if any(f.key()):
        nid = hid("indication", ind_id, *f.key())
        g.add("indication", nid, indication_id=nid, label=f.label(scope.indication_label), parent_id=ind_id,
              ncit_code=scope.ncit_code, setting=f.setting, line=f.line, biomarker=f.biomarker,
              combination=f.combination)
        g.edge("decision", dec_id, "FOR_NARROWER_INDICATION", "indication", nid, method="curated", passage_id=pid,
               attrs={"population": c.population})
    for nct in f.trials:
        g.edge("decision", dec_id, "SUPPORTED_BY", "trial", nct, method="curated", passage_id=pid)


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
    withdrawn = m.status.lower() == "application withdrawn"
    if withdrawn:
        # The applicant withdrew before a decision: the indication it asked
        # for is the one in the row, and nothing is authorised.
        dec_id = hid("decision", m.product_number, "withdrawn")
        g.add("decision", dec_id, decision_id=dec_id, application_id=app_id, agency="EMA",
              kind="application_withdrawn", submission=None, status=m.status,
              action_date=m.withdrawal_date, population=None)
    else:
        # The report's conditional flag is today's state: a conditional MA
        # since made standard reads as a marketing authorisation.
        dec_id = hid("decision", m.product_number, "MA")
        g.add("decision", dec_id, decision_id=dec_id, application_id=app_id, agency="EMA",
              kind="conditional_ma" if m.conditional else "marketing_authorisation", submission=None, status=m.status,
              action_date=m.authorisation_date, population=None)
    g.edge("application", app_id, "DECIDED", "decision", dec_id, method="registry_api", passage_id=row_pid)
    for i, sentence in enumerate(regulatory.indication_passages(m.indication, scope.indication_terms)):
        pid = g.passage(doc, "prose", f"row {m.row} · Therapeutic indication · sentence {i + 1}", sentence)
        if withdrawn:
            g.edge("decision", dec_id, "FOR_INDICATION", "indication", ind_id, method="structured_parse",
                   passage_id=pid)
        else:
            g.edge("application", app_id, "INDICATED_FOR", "indication", ind_id, method="structured_parse",
                   passage_id=pid)


_PLACEBO_WORD = re.compile(r"\b(placebos?|vehicle|sham)\b", re.I)
# "Placebo (for Dupilumab)", "Matching Placebo", "Saline placebo for pembrolizumab", "Placebo Erlotinib": placebo
# within the first words of the name; "AZD9291 80 mg + placebo" is the drug (a double-dummy).
_PLACEBO_NAME = re.compile(r"^\W*(?:[\w-]+\s+){0,2}(placebos?|vehicle|sham)\b", re.I)
_DRUG_KINDS = ("DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT")


def _is_active_drug(intervention: str) -> bool:
    """A registered intervention that is a test or comparator drug: "Drug: Dupilumab", not "Drug: Placebo
    (for Dupilumab)" nor "Other: Topical Corticosteroid (TCS)"."""
    kind, _, name = intervention.partition(":")
    return kind.strip().upper() in _DRUG_KINDS and not _PLACEBO_NAME.search(name)


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())  # "PF04965842" is "PF-04965842"


def _gives(interventions, names: tuple[str, ...]) -> bool:
    return any(_squash(n) in _squash(i) for i in interventions if _is_active_drug(i) for n in names if _squash(n))


def _common(arms: list[dict]) -> set[str]:
    """Interventions every arm gets (two arms or more)."""
    return set.intersection(*(set(a.get("interventions", [])) for a in arms)) if len(arms) > 1 else set()


def arm_kinds(arms: list[dict], product_names: tuple[str, ...] = ()) -> list[str]:
    """placebo | active | experimental | other for each registered arm group. Sponsors type arms loosely: a
    placebo arm EXPERIMENTAL (SOLO 1, METREO), the test drug ACTIVE_COMPARATOR (roflumilast's Trial 5), the
    chemotherapy control EXPERIMENTAL (CheckMate 227). So, setting aside what every arm gets (background
    therapy: topical steroids, chemotherapy under an add-on): a PLACEBO_COMPARATOR stays placebo (Measure Up 1's
    placebo arm also switches to the drug later); an arm whose other drugs are all placebo is placebo; when the
    product under study can be found, an arm that gives it is experimental and one giving other drugs is the
    active control; otherwise the registered type decides."""
    common = {i for i in _common(arms) if not _gives([i], product_names)}  # the product is never background
    own = [[i for i in a.get("interventions", []) if i not in common] for a in arms]
    product_found = any(_gives(ivs, product_names) for ivs in own)
    out = []
    for a, ivs in zip(arms, own):
        t = (a.get("type") or "").upper()
        drugs = [i for i in ivs if i.partition(":")[0].strip().upper() in _DRUG_KINDS]
        active = [i for i in drugs if _is_active_drug(i)]
        if not ivs and any(_is_active_drug(i) for i in common):
            out.append("active")  # the background alone is the control: chemotherapy in PAPILLON
            continue
        if t in ("PLACEBO_COMPARATOR", "SHAM_COMPARATOR") or (drugs and not active) \
                or (not active and _PLACEBO_WORD.search(a.get("label") or "")):
            out.append("placebo")
        elif product_found and active:
            out.append("experimental" if _gives(ivs, product_names) else "active")
        elif t == "ACTIVE_COMPARATOR":
            out.append("active")
        else:
            out.append("experimental" if t == "EXPERIMENTAL" else "other")
    return out


def control_of(arms: list[dict]) -> str:
    """What a trial compares against, from its registered arms: placebo | active | placebo_and_active | none."""
    kinds = {a["kind"] for a in arms}
    placebo, active = "placebo" in kinds, "active" in kinds
    return ("placebo_and_active" if placebo and active else "placebo" if placebo else "active" if active
            else "none")


def background_of(arms: list[dict], product_names: tuple[str, ...] = ()) -> list[str]:
    """What every arm gets besides placebo and the product under study: the background therapy (CHRONOS:
    topical corticosteroids; KEYNOTE-407: the chemotherapy pembrolizumab is added to)."""
    return sorted(i for i in _common(arms) if not _PLACEBO_NAME.search(i.partition(":")[2])
                  and not _gives([i], product_names))


def _design(g: Graph, doc: str, st, product_names: tuple[str, ...]) -> dict:
    """The registered design on the trial node, with the passage it is read from."""
    arms = [{"label": a.label, "type": a.type, "interventions": list(a.interventions)} for a in st.arm_groups]
    text = "; ".join(filter(None, (
        f"Allocation: {st.allocation}" if st.allocation else None,
        f"Intervention model: {st.intervention_model}" if st.intervention_model else None,
        f"Masking: {st.masking}" if st.masking else None,
        *(f"Arm {a.label} ({a.type or 'type not stated'}): {', '.join(a.interventions) or 'no intervention named'}"
          for a in st.arm_groups))))
    pid = g.passage(doc, "structured", "protocolSection.designModule.designInfo; armsInterventionsModule.armGroups",
                    text) if text else None
    for a, kind in zip(arms, arm_kinds(arms, product_names)):
        a["kind"] = kind
    return dict(allocation=st.allocation, intervention_model=st.intervention_model, masking=st.masking,
                control=control_of(arms) if arms else None, background=json.dumps(background_of(arms, product_names)) if arms else None,
                arm_groups=json.dumps(arms) if arms else None, design_passage_id=pid)


def _trial(g: Graph, cache: Cache, conformer: Conformer, nct: str, scope: Scope, ind_id,
           p: ProductScope, product_id: str):
    entry = cache.entry("ctgov", nct, "json")
    st = ctgov_parse.parse_study(json.loads(entry.path.read_text()))
    doc = g.document(entry, kind="registry_record", source="ctgov", title=f"{nct} {st.brief_title}",
                     version=st.last_update, url=f"https://clinicaltrials.gov/study/{nct}", key=nct)
    g.max_age[nct] = st.max_age_years
    g.trial_names[nct] = smpc_parse.trial_names(
        st.acronym, st.org_study_id, st.secondary_ids,
        extra=[g.label_acronyms.get(nct), *(name for name, n in p.trial_names if n == nct)])
    g.titles[nct] = tuple(t for t in (st.brief_title, st.official_title) if t)
    curated_name = next((name for name, n in p.trial_names if n == nct), None)
    g.add("trial", nct, trial_id=nct, acronym=st.acronym or g.label_acronyms.get(nct) or curated_name,
          title=st.brief_title, phases=",".join(st.phases),
          status=st.status, enrollment=st.enrollment, sponsor=st.sponsor, start_date=st.start_date,
          completion_date=st.completion_date, has_results=st.has_results,
          **_design(g, doc, st, (p.inn, *p.codes)))
    cond_pid = g.passage(doc, "structured", "protocolSection.conditionsModule.conditions", "; ".join(st.conditions))
    # The scope put the trial here (a label section or the curated list for
    # this indication), so it studies the indication whatever the registry's
    # condition list says; `registry_api` when the conditions say so too.
    on_registry = any(t.lower() in c.lower() for c in st.conditions for t in scope.indication_terms)
    g.edge("trial", nct, "STUDIES", "indication", ind_id, method="registry_api" if on_registry else "curated",
           passage_id=cond_pid)

    # The product the trial tests: by INN or development code in the registered
    # interventions, else as curated (the label or scope named the trial).
    names = [n for name, other in st.interventions for n in (name, *other)]
    iv_pid = g.passage(doc, "structured", "protocolSection.armsInterventionsModule.interventions",
                       "; ".join(names) or "(no interventions registered)")
    wanted = [w.lower() for w in (p.inn, *p.codes)]
    named = any(w in n.lower() for n in names for w in wanted)
    g.edge("product", product_id, "TESTED_IN", "trial", nct, method="registry_api" if named else "curated",
           passage_id=iv_pid)

    # Registered endpoints, conformed.
    by_title: dict[str, str] = {}
    for o in st.outcomes:
        te_id = _trial_endpoint(g, conformer, doc, nct, o.level, o.measure, o.description, o.time_frame,
                                o.locator, scope)
        by_title.setdefault(_norm(o.measure), te_id)

    # Posted results. A results outcome is matched to its registered outcome by title.
    level_of = {"PRIMARY": "primary", "SECONDARY": "secondary"}
    outcome_te: dict[int, str] = {}
    onc_roles = scope.oncology and any(_names_product(r.group_title, p) for r in st.results)
    for r in st.results:
        te_id = by_title.get(_norm(r.title))
        if te_id is None:
            te_id = _trial_endpoint(g, conformer, doc, nct, level_of.get(r.outcome_type, "other"), r.title, None,
                                    r.time_frame, f"resultsSection.outcomeMeasuresModule.outcomeMeasures[{r.outcome_index}]",
                                    scope)
            by_title[_norm(r.title)] = te_id
        # An oncology control is active (chemotherapy, docetaxel), so the
        # arm that does not name the product is the control.
        role = (("experimental" if _names_product(r.group_title, p) else "control") if onc_roles
                else arm_role(r.group_title))
        arm_id = g.add("arm", hid("arm", nct, _norm(r.group_title)), arm_id=hid("arm", nct, _norm(r.group_title)),
                       trial_id=nct, title=r.group_title, role=role)
        g.edge("trial", nct, "HAS_ARM", "arm", arm_id, method="registry_api",
               passage_id=g.passage(doc, "structured", f"resultsSection…groups[{r.group_id}]", r.group_title))
        text = f"{r.title} | {r.group_title} | {r.category + ' | ' if r.category else ''}{r.value_text} {r.unit or ''}".strip()
        pid = g.passage(doc, "structured", r.locator, text)
        rid = hid("result", "ctgov", nct, r.locator)
        g.add("result", rid, result_id=rid, trial_id=nct, trial_endpoint_id=te_id, arm_id=arm_id, source="ctgov",
              row_label=r.category, statistic=r.param_type, value_text=r.value_text, value_num=r.value_num,
              unit=r.unit, n=r.n, lower=r.lower, upper=r.upper, passage_id=pid, link_method="registry_api",
              link_confidence=1.0, spread=r.spread, dispersion=r.dispersion)
        g.edge("trial", nct, "REPORTS", "result", rid, method="registry_api", passage_id=pid)
        if scope.oncology:
            meta = st.outcome_meta.get(r.outcome_index)
            g.rows["result"][rid].update(
                population_id=_population_node(g, nct, r.group_title if onc.biomarker_criteria(r.group_title)
                                               else (meta.population if meta else None)),
                analysis_id=_analysis(g, nct, "ctgov", onc.analysis_of(
                    (r.time_frame or "", meta.description if meta else ""))),
                estimate=_REGISTRY_ESTIMATE.get((r.param_type or "").upper()))
            outcome_te[r.outcome_index] = te_id
    if scope.oncology:
        _registry_effects(g, doc, nct, st, outcome_te, p)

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


_NOT_RESULTS_RE = re.compile(r"demographic|baseline characteristics", re.I)
_DIFFERENCE_ROW_RE = re.compile(r"\bdifference\b|\bratio\b", re.I)
_CI_LABEL_RE = re.compile(r"\(?\s*95\s*%\s*CI\s*\)?", re.I)
_NOT_A_VALUE_RE = re.compile(r"^\s*(n|p[- ]?values?)\s*$", re.I)


def _label_results(g: Graph, conformer: Conformer, p: ProductScope, label_entry, parsed, scope: Scope):
    """Label table values, placed on a trial, an arm and (where unambiguous) a
    registered endpoint, so they sit beside the registry's numbers."""
    label_doc = hid("doc", "openfda_label", json.loads(label_entry.path.read_text())["results"][0].get("set_id"))
    secs = {s.number for s in scope.label_sections(parsed)}
    acronyms: dict[str, str] = {}
    for c in parsed.citations:
        if c.section in secs and c.acronym:
            acronyms.setdefault(c.acronym, c.nct_id)
    for name, nct in p.trial_names:  # "Trial 5" in Daliresp's label
        acronyms.setdefault(name, nct)
    trial_eps = g.rows.get("trial_endpoint", {})
    endpoints = g.rows.get("endpoint", {})
    arms = g.rows.get("arm", {})

    for table in parsed.tables:
        if table.number is None or parsed.table_sections.get(table.number) not in secs:
            continue
        if _NOT_RESULTS_RE.search(table.caption or ""):
            continue  # who was enrolled, not what happened to them
        values = label_parse.trial_rows(label_parse.table_values(table, parsed.table_sections.get(table.number)),
                                        acronyms)
        for v in values:
            if v.statistic is None and _DIFFERENCE_ROW_RE.search(v.row_label):
                # "LS Mean Difference from Placebo (95% CI)" as a row of its own.
                v = dataclasses.replace(v, statistic="difference")
            nct, trial_header = label_parse.trial_for_column(v.column_path, v.caption, acronyms)
            if nct is None or nct not in g.rows.get("trial", {}):
                continue
            arm_name, subgroup, header_n = label_parse.column_arm(v.column_path, trial_header)
            if v.statistic and (arm_role(arm_name) == "placebo" or v.value_num is None and v.value_text.strip() in
                                ("-", "–", "—", "NA", "N/A")):
                continue  # the placebo column of a difference row
            if subgroup is None:
                subgroup = _caption_subgroup(v.caption, g.max_age.get(nct))
            if v.statistic:
                arm_name = f"{arm_name} vs placebo (difference)"
            pid = g.passage(label_doc, "table_cell", v.locator,
                            f"{v.caption} | {v.row_label} | {' / '.join(v.column_path)} | {v.value_text}")
            if v.row_label.lower().startswith("number of") or _NOT_A_VALUE_RE.match(v.row_label):
                continue  # the N row (carried on each value as `n` instead), or a p-value
            arm_id = _label_arm(g, arms, nct, arm_name, subgroup, p)
            # Endpoint: conform the row (timepoint from the caption), then
            # the trial's registered endpoint with the same measurement and
            # timepoint whose numbers (75 in EASI-75, 0 and 1 in IGA 0/1)
            # include the row's.
            te_id, method, conf = _place_on_endpoint(conformer, g, nct, v, trial_eps, endpoints, scope,
                                                     population=subgroup)
            n = header_n or _label_n(table, v)
            ci = _ci(v.value_text)
            value_num = v.value_num if v.value_num is not None else _leading_number(v.value_text)
            rid = hid("result", "fda_label", label_doc, v.locator)
            g.add("result", rid, result_id=rid, trial_id=nct, trial_endpoint_id=te_id, arm_id=arm_id,
                  source="fda_label", row_label=v.row_label, statistic=v.statistic or "label_table",
                  value_text=v.value_text, value_num=value_num, unit=v.unit, n=n,
                  lower=ci[0] if ci else None, upper=ci[1] if ci else None, passage_id=pid,
                  link_method=method, link_confidence=conf)
            g.edge("document", label_doc, "REPORTS", "result", rid, method="structured_parse", passage_id=pid,
                   attrs={"table": v.table_number})


# ── oncology: populations, analyses, effects, label statistic blocks ──────

_REGISTRY_ESTIMATE = {"MEDIAN": "median", "NUMBER": "proportion", "COUNT_OF_PARTICIPANTS": "count",
                      "MEAN": "mean", "LEAST_SQUARES_MEAN": "mean", "GEOMETRIC_MEAN": "mean"}
_EFFECT_MEASURE = (("hazard", "hazard_ratio"), ("odds", "odds_ratio"), ("risk ratio", "risk_ratio"),
                   ("relative risk", "risk_ratio"), ("difference", "difference"))


def _population_node(g: Graph, nct: str, text: str | None) -> str:
    """The population node for what a source says about who a value is about."""
    label, crit, itt = onc.population_of(text)
    pop_id = hid("population", nct, label.lower())
    g.add("population", pop_id, population_id=pop_id, trial_id=nct, label=label,
          biomarker_criteria=json.dumps(crit) if crit else None, assay=None, is_itt=itt)
    return pop_id


def _analysis(g: Graph, nct: str, source: str, a: onc.AnalysisNote) -> str:
    aid = hid("analysis", nct, source, a.kind, a.label)
    g.add("analysis", aid, analysis_id=aid, trial_id=nct, kind=a.kind, label=a.label, data_cutoff=a.data_cutoff,
          events=a.events, information_fraction=a.information_fraction)
    return aid


def _names_product(title: str, p: ProductScope) -> bool:
    t = title.lower()
    return any(w and w.lower() in t for w in (p.inn, p.fda_brand, p.product, *p.codes))


def _registry_effects(g: Graph, doc: str, nct: str, st, outcome_te: dict[int, str], p: ProductScope) -> None:
    """Posted analyses (a hazard ratio, a difference in proportions) as
    effects between two registry groups, the product's group first."""
    frames = {r.outcome_index: " ".join(x for x in (r.time_frame, getattr(st.outcome_meta.get(r.outcome_index),
                                                                          "description", None)) if x)
              for r in st.results}
    for a in st.analyses:
        if len(a.group_titles) != 2:
            continue
        exp, ctl = a.group_titles
        if _names_product(ctl, p) and not _names_product(exp, p):
            exp, ctl = ctl, exp
        measure = next((m for k, m in _EFFECT_MEASURE if k in (a.param_type or "").lower()), "other")
        text = (f"{a.title} | {exp} vs {ctl} | {a.param_type}: {a.value_text}"
                f"{f' ({a.ci_pct:g}% CI {a.lower:g}, {a.upper:g})' if a.lower is not None and a.upper is not None and a.ci_pct else ''}"
                f"{f'; p {a.p_value}' if a.p_value else ''}{f'; {a.method}' if a.method else ''}")
        pid = g.passage(doc, "structured", a.locator, text)
        meta = st.outcome_meta.get(a.outcome_index)
        eid = hid("effect", "ctgov", nct, a.locator)
        g.add("effect", eid, effect_id=eid, trial_id=nct, trial_endpoint_id=outcome_te.get(a.outcome_index),
              population_id=_population_node(g, nct, meta.population if meta else None),
              analysis_id=_analysis(g, nct, "ctgov", onc.analysis_of((frames.get(a.outcome_index) or "",))),
              experimental_arm=hid("arm", nct, _norm(exp)), control_arm=hid("arm", nct, _norm(ctl)),
              source="ctgov", row_label=a.param_type, measure=measure, value=a.value_num, value_text=a.value_text,
              lower=a.lower, upper=a.upper, ci_level=a.ci_pct, p_value=a.p_value,
              stratified=bool(re.search(r"stratif", f"{a.method} {a.comment}", re.I)) or None,
              method=a.method, passage_id=pid)
        g.edge("trial", nct, "REPORTS", "effect", eid, method="registry_api", passage_id=pid)


_ESTIMATE = {"median": "median", "proportion": "proportion", "landmark": "km_landmark", "events": "events",
             "count": "count"}
_FORM_FOR = {"median": "time_to_event", "events": "time_to_event", "hazard_ratio": "time_to_event",
             "proportion": "responder_proportion", "count": "responder_proportion",
             "difference": "responder_proportion", "landmark": "event_free_rate_at_timepoint"}


def _onco_arm(g: Graph, arms: dict, nct: str, arm_name: str, p: ProductScope) -> str:
    """The registry group a label column reports on: the one group that names
    the product, or the one that does not (the control), else the closest by
    words; a label-only arm when none fits."""
    mine = _names_product(arm_name, p)
    cands = [a for a in arms.values() if a["trial_id"] == nct and a["role"] != "difference"
             and _names_product(a["title"], p) == mine and not _SUBGROUP_ARM_RE.search(a["title"])]
    if len(cands) == 1:
        return cands[0]["arm_id"]
    want = arm_key(arm_name, p.fda_brand, p.inn)
    scored = sorted(((len(want & arm_key(a["title"], p.fda_brand, p.inn)) / max(1, len(want)), a) for a in cands),
                    key=lambda x: -x[0])
    if scored and scored[0][0] >= 0.5 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
        return scored[0][1]["arm_id"]
    arm_id = hid("arm", nct, _norm(arm_name))
    return g.add("arm", arm_id, arm_id=arm_id, trial_id=nct, title=arm_name,
                 role="placebo" if "placebo" in arm_name.lower() else ("experimental" if mine else "control"))


_SUBGROUP_ENDPOINT_RE = re.compile(r"\bby (?:baseline )?PD-?L1\b|\bby [\w-]+ (?:expression|status|subgroup)\b|"
                                   r"\bin (?:participants|patients|subjects) with\b|\bsubgroup", re.I)


def _onco_place(conformer, g: Graph, nct: str, v: onc.OncoValue, scope: Scope) -> tuple[str | None, str, float]:
    """The registered endpoint a label statistic belongs to: the same named
    endpoint (PFS, OS, DoR) or measurement, then the form the statistic
    implies, primary before secondary, and the same assessor."""
    if v.endpoint is None or v.endpoint.startswith(("Complete", "Partial")):
        return None, "unplaced", 0.0
    named = meas = None
    for text in (v.endpoint, v.endpoint_text):  # the canonical name first, then the label's own words
        res = conformer.conform(nct, "secondary", text, None, None, scope.ta_id)
        named, meas = getattr(res, "named_endpoint_id", None), getattr(res, "measurement_id", None)
        if named or meas:
            break
    want_form = _FORM_FOR.get(v.kind)
    best, best_score, tie = None, 0, False
    for te in g.rows.get("trial_endpoint", {}).values():
        if te["trial_id"] != nct:
            continue
        ep = g.rows["endpoint"].get(te["endpoint_id"], {})
        text = f"{te['registered_text']} {te.get('description') or ''}"
        # The title says whether the endpoint is intracranial; a description
        # may mention CNS lesions in passing (CHECKMATE-057's ORR).
        intracranial = bool(re.search(r"\bCNS\b|intracranial", te["registered_text"], re.I))
        if intracranial != v.endpoint.startswith("Intracranial"):
            continue
        score = 0
        if named and ep.get("named_endpoint_id") == named:
            score += 4
        elif not named and meas and ep.get("measurement_id") == meas and not ep.get("named_endpoint_id"):
            score += 2
        else:
            continue
        if want_form and ep.get("form_id") == want_form:
            score += 2
        if te["level"] == "primary":
            score += 1
        if v.assessor and (ep.get("assessor") or onc.assessor_of(text)) == v.assessor:
            score += 1
        # The whole-population endpoint before its subgroup copy ("ORR by
        # PD-L1 expression"), unless the label value is about a subgroup.
        if _SUBGROUP_ENDPOINT_RE.search(te["registered_text"]) and not v.population:
            score -= 1
        if score > best_score:
            best, best_score, tie = te["trial_endpoint_id"], score, False
        elif score == best_score:
            tie = True
    if best is None:
        return None, "unplaced", 0.0
    return best, "oncology endpoint match", 0.6 if tie else 0.9


def _onco_label_results(g: Graph, conformer: Conformer, p: ProductScope, label_entry, parsed, scope: Scope):
    """Oncology label tables, read as statistic blocks: each arm's events,
    median, response rate and landmark as results; hazard ratios,
    differences and p-values as effects between arms. Each carries its
    population and the analysis its footnotes name."""
    label_doc = hid("doc", "openfda_label", json.loads(label_entry.path.read_text())["results"][0].get("set_id"))
    secs = {s.number for s in scope.label_sections(parsed)}
    acronyms: dict[str, str] = {}
    for c in parsed.citations:
        if c.section in secs and c.acronym:
            acronyms.setdefault(c.acronym, c.nct_id)
    for name, nct in p.trial_names:
        acronyms.setdefault(name, nct)
    found = []
    for table in parsed.tables:
        if table.number is None or parsed.table_sections.get(table.number) not in secs:
            continue
        if _NOT_RESULTS_RE.search(table.caption or ""):
            continue
        nct, _ = label_parse.trial_for_column((), table.caption, acronyms)
        if nct is None or nct not in g.rows.get("trial", {}):
            continue
        found.append((table, nct, ""))
    _onco_tables(g, conformer, p, scope, label_doc, "fda_label", found)


def _onco_smpc_results(g: Graph, conformer: Conformer, p: ProductScope, doc: str, scope: Scope,
                       tables: list[smpc_parse.SmpcTable], product_id) -> None:
    """Oncology SmPC tables, read as statistic blocks like the label's: the
    PDF table rebuilt as rows of text, its trial named by the caption or a
    header."""
    names = {nct: g.trial_names.get(nct, []) for nct in g.rows.get("trial", {})
             if ("product", product_id, "TESTED_IN", "trial", nct) in g.edges}
    found = []
    for t in tables:
        if not t.grid or _NOT_RESULTS_RE.search(t.caption or ""):
            continue
        nct, _ = smpc_parse.trial_for_path(tuple(h for row in t.grid[:t.header_rows] for h in row if h), t.caption,
                                           names)
        if nct is None:
            continue
        rows = [[label_parse.Cell(text, header=i < t.header_rows) for text in row] for i, row in enumerate(t.grid)]
        found.append((label_parse.Table(-1, t.number, t.caption, rows, t.header_rows), nct, f"SmPC p.{t.page} "))
    _onco_tables(g, conformer, p, scope, doc, "ema_smpc", found)


def _onco_tables(g: Graph, conformer: Conformer, p: ProductScope, scope: Scope, doc: str, source: str,
                 found: list[tuple]) -> None:
    """Results and effects from oncology efficacy tables, each with its
    trial: per arm statistics on the registry's arms, comparisons between
    the product's arm and the control, each with population and data cut,
    placed on the registered endpoint they report."""
    label_doc = doc
    arms = g.rows.get("arm", {})
    for table, nct, prefix in found:
        effects: dict[tuple, str] = {}  # (endpoint, population, arms) -> the effect a p-value row belongs to
        for v in onc.table_values(table):
            if prefix:
                v.locator = prefix + v.locator
            pid = g.passage(label_doc, "table_cell", v.locator,
                            f"{v.caption} | {v.endpoint_text} | {v.row_label} | "
                            f"{' / '.join(x for x in (v.population, v.arm or ' vs '.join(v.arms)) if x)} | "
                            f"{v.parsed.text}")
            pop_id = _population_node(g, nct, v.population)
            an_id = _analysis(g, nct, source, onc.analysis_of(v.footnotes))
            te_id, method, conf = _onco_place(conformer, g, nct, v, scope)
            pv = v.parsed
            if v.arm is not None:
                arm_id = _onco_arm(g, arms, nct, v.arm, p)
                rid = hid("result", source, label_doc, v.locator)
                g.add("result", rid, result_id=rid, trial_id=nct, trial_endpoint_id=te_id, arm_id=arm_id,
                      source=source, row_label=f"{v.endpoint_text} | {v.row_label}", statistic=v.kind,
                      value_text=pv.text, value_num=pv.value, unit=pv.unit or ("months" if v.kind == "median" else None),
                      n=v.n, lower=pv.lower if pv.bounds == "ci" else None,
                      upper=pv.upper if pv.bounds == "ci" else None, passage_id=pid, link_method=method,
                      link_confidence=conf, population_id=pop_id, analysis_id=an_id,
                      estimate=_ESTIMATE.get(v.kind, v.kind), censored=pv.censored or None)
                g.edge("document", label_doc, "REPORTS", "result", rid, method="structured_parse", passage_id=pid,
                       attrs={"table": v.table_number})
                continue
            exp = _onco_arm(g, arms, nct, v.arms[0], p)
            ctl = _onco_arm(g, arms, nct, v.arms[-1], p) if len(v.arms) > 1 else None
            key = (v.endpoint, v.population, v.arms)
            notes = " ".join(v.footnotes) + " " + v.row_label
            if v.kind == "p_value" and key in effects:
                g.rows["effect"][effects[key]]["p_value"] = pv.text
                continue
            measure = {"hazard_ratio": "hazard_ratio", "difference": "difference"}.get(v.kind, "p_value")
            eid = hid("effect", source, label_doc, v.locator)
            g.add("effect", eid, effect_id=eid, trial_id=nct, trial_endpoint_id=te_id, population_id=pop_id,
                  analysis_id=an_id, experimental_arm=exp, control_arm=ctl, source=source,
                  row_label=f"{v.endpoint_text} | {v.row_label}", measure=measure,
                  value=pv.value if measure != "p_value" else None, value_text=pv.text,
                  lower=pv.lower, upper=pv.upper, ci_level=v.ci_level or (95.0 if pv.lower is not None else None),
                  p_value=pv.p_value or (pv.text if measure == "p_value" else None),
                  stratified=True if re.search(r"stratif", notes, re.I) else None,
                  method=_method(notes), passage_id=pid)
            effects[key] = eid
            g.edge("document", label_doc, "REPORTS", "effect", eid, method="structured_parse", passage_id=pid,
                   attrs={"table": v.table_number})


def _abstract_effects(g: Graph, conformer: Conformer, doc: str, pmid: str, ab, nct: str, p: ProductScope,
                      scope: Scope) -> None:
    """Hazard ratios an oncology abstract states, graded `publication`: on
    the endpoint the sentence names, between the product's registry arm and
    the other one (when the trial has exactly two)."""
    arms = [a for a in g.rows.get("arm", {}).values() if a["trial_id"] == nct and a["role"] in ("experimental", "control")
            and not _SUBGROUP_ARM_RE.search(a["title"])]
    mine = [a for a in arms if _names_product(a["title"], p)]
    other = [a for a in arms if not _names_product(a["title"], p)]
    exp = mine[0]["arm_id"] if len(mine) == 1 else None
    ctl = other[0]["arm_id"] if len(other) == 1 else None
    for sent in abstract_parse.sentences(ab.text):
        for e in onc.abstract_effects(sent):
            v = onc.OncoValue(None, ab.title, e.endpoint, e.endpoint, "hazard ratio", "hazard_ratio", -1, None, (),
                              e.population, None, onc.Parsed(e.value, e.value_text, None, e.lower, e.upper, "ci"),
                              (sent,), f"abstract sentence {hid(sent)[:8]}")
            te_id, _, _ = _onco_place(conformer, g, nct, v, scope)
            pid = g.passage(doc, "prose", v.locator, sent)
            eid = hid("effect", "publication", pmid, nct, e.endpoint, e.population, e.value)
            g.add("effect", eid, effect_id=eid, trial_id=nct, trial_endpoint_id=te_id,
                  population_id=_population_node(g, nct, e.population),
                  analysis_id=_analysis(g, nct, "publication", onc.analysis_of((sent,))),
                  experimental_arm=exp, control_arm=ctl, source="publication", row_label=e.endpoint,
                  measure="hazard_ratio", value=e.value, value_text=e.value_text,
                  lower=e.lower, upper=e.upper, ci_level=e.ci_level, p_value=e.p_value,
                  stratified=True if re.search(r"stratif", sent, re.I) else None, method=_method(sent),
                  passage_id=pid)
            g.edge("publication", pmid, "REPORTS", "effect", eid, method="rules", passage_id=pid)


def _method(text: str) -> str | None:
    for rx, name in ((r"\bCox\b", "Cox proportional hazards"), (r"log-?rank", "log-rank test"),
                     (r"Miettinen|Nurminen", "Miettinen-Nurminen"), (r"\bCMH\b|Cochran", "Cochran-Mantel-Haenszel")):
        if re.search(rx, text, re.I):
            return name
    return None


class PdfWork:
    """The slow PDF reading, done in worker processes from the start of the
    build while the rest of it runs: each SmPC's 5.1 tables (the page layout
    is most of a build's time), one job per PDF for every indication it is
    read for, and the paragraphs of each regulator report and SmPC, which
    both comments and search read."""

    def __init__(self, cache: Cache, scopes: Sequence[Scope]):
        terms: dict[str, list[tuple[str, ...]]] = {}  # SmPC slug -> each indication's terms
        paragraphs: dict[Path, re.Pattern | None] = {}
        for sc in scopes:
            for p in sc.products:
                if p.smpc and cache.has("ema_pi", p.smpc_slug, "pdf"):
                    terms.setdefault(p.smpc_slug, []).append(sc.indication_terms)
                    paragraphs[cache.path("ema_pi", p.smpc_slug, "pdf")] = chunk_text.SMPC_END
                for doc in regulator_docs(cache, p, sc):
                    paragraphs[doc.entry.path] = None
        for gd in guidance_for(scopes):
            if cache.has("guidance", gd.key, "pdf"):
                paragraphs[cache.path("guidance", gd.key, "pdf")] = None
        self._terms = terms
        # spawn, not fork: the build holds DuckDB's threads, which a fork would copy mid-flight.
        workers = max(1, min(len(terms) + len(paragraphs), os.cpu_count() or 1))
        self._pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        # Largest first, so the longest jobs don't start last.
        self._tables = {slug: self._pool.submit(smpc_parse.parse_smpc_indications,
                                                cache.path("ema_pi", slug, "pdf").read_bytes(), ts)
                        for slug, ts in sorted(terms.items(),
                                               key=lambda kv: -cache.path("ema_pi", kv[0], "pdf").stat().st_size)}
        self._paragraphs = {path: self._pool.submit(regulator.pdf_passages, path.read_bytes(), stop=stop)
                            for path, stop in paragraphs.items()}

    def smpc_tables(self, slug: str, terms: tuple[str, ...]) -> list[smpc_parse.SmpcTable]:
        return self._tables[slug].result()[self._terms[slug].index(terms)]

    def paragraphs(self, path: Path) -> list[regulator.Passage]:
        return self._paragraphs[path].result()

    def __enter__(self) -> PdfWork:
        return self

    def __exit__(self, *exc) -> None:
        self._pool.shutdown(cancel_futures=True)


def _smpc_results(g: Graph, conformer: Conformer, p: ProductScope, entry: CacheEntry, scope: Scope,
                  tables: list[smpc_parse.SmpcTable], product_id):
    """The efficacy tables of the EU SmPC's section 5.1, placed like label
    tables: on a trial (named in the column header or caption), an arm, and
    where unambiguous a registered endpoint."""
    if not tables:
        return
    doc = g.document(entry, kind="eu_smpc", source="ema_pi", title=f"{p.product} EU product information (SmPC)",
                     key=p.smpc_slug)
    contents = g.passage(doc, "structured", "section 5.1 · tables",
                         "; ".join(f"Table {t.number} (p.{t.page}): {t.caption}" for t in tables))
    ema_app = next((a["application_id"] for a in g.rows.get("application", {}).values()
                    if a["agency"] == "EMA" and a["product_id"] == product_id), None)
    if ema_app:
        g.edge("application", ema_app, "HAS_DOCUMENT", "document", doc, method="registry_api", passage_id=contents)
    if scope.oncology:
        _onco_smpc_results(g, conformer, p, doc, scope, tables, product_id)
        return
    names = {nct: g.trial_names.get(nct, []) for nct in g.rows.get("trial", {})
             if ("product", product_id, "TESTED_IN", "trial", nct) in g.edges}
    trial_eps = g.rows.get("trial_endpoint", {})
    endpoints = g.rows.get("endpoint", {})
    arms = g.rows.get("arm", {})
    for table in tables:
        n_by_column = {v.column_path: int(v.value_num) for v in table.values
                       if smpc_parse.is_n_row(v.row_label) and v.value_num is not None}
        for v in table.values:
            if smpc_parse.is_n_row(v.row_label) or _NOT_A_VALUE_RE.match(v.row_label):
                continue
            nct, trial_header = smpc_parse.trial_for_path(v.column_path, v.caption, names)
            if nct is None:
                continue
            arm_name, subgroup, header_n = smpc_parse.column_arm(v.column_path, trial_header, names[nct], p.inn)
            if not arm_name:
                continue
            if subgroup is None:
                subgroup = _caption_subgroup(v.caption, g.max_age.get(nct))
            if v.statistic:
                arm_name = f"{arm_name} vs placebo (difference)"
            pid = g.passage(doc, "table_cell", v.locator,
                            f"{v.caption} | {v.row_label} | {' / '.join(v.column_path)} | {v.value_text}")
            arm_id = _label_arm(g, arms, nct, arm_name, subgroup, p)
            te_id, method, conf = _place_on_endpoint(conformer, g, nct, v, trial_eps, endpoints, scope,
                                                     population=subgroup, source="smpc")
            ci = _ci(v.value_text)
            rid = hid("result", "ema_smpc", doc, v.locator)
            g.add("result", rid, result_id=rid, trial_id=nct, trial_endpoint_id=te_id, arm_id=arm_id,
                  source="ema_smpc", row_label=v.row_label, statistic=v.statistic or "smpc_table",
                  value_text=v.value_text, value_num=v.value_num, unit=v.unit,
                  n=header_n or n_by_column.get(v.column_path),
                  lower=ci[0] if ci else None, upper=ci[1] if ci else None, passage_id=pid,
                  link_method=method, link_confidence=conf)
            g.edge("document", doc, "REPORTS", "result", rid, method="structured_parse", passage_id=pid,
                   attrs={"table": v.table_number})


def _chunks(g: Graph, cache: Cache, scopes: Sequence[Scope], log, pdfs: PdfWork) -> None:
    """Every cached document's own text as passages for search (see
    chunks.py): the EMA reports and FDA reviews whole, the US label's
    sections, the SmPC, abstracts and registry descriptions. Each document is
    tied to its product, for search's product filter."""
    before = len(g.rows.get("passage", {}))
    by_path = {d["cache_path"]: d["doc_id"] for d in g.rows.get("document", {}).values() if d.get("cache_path")}

    def add(doc_id: str, product_id: str, pieces) -> None:
        g.add("document_product", f"{doc_id}:{product_id}", doc_id=doc_id, product_id=product_id)
        for locator, text in pieces:
            g.passage(doc_id, "chunk", locator, text)

    done: set[str] = set()
    for sc in scopes:
        trials_by_product = scope_trial_ids(cache, sc)
        for p in sc.products:
            product_id = hid("product", p.inn)
            if p.fda_brand and cache.has("openfda_label", label_key(p), "json"):
                entry = cache.entry("openfda_label", label_key(p), "json")
                doc_id = by_path.get(str(entry.path))
                if doc_id:
                    add(doc_id, product_id, chunk_text.label_chunks(json.loads(entry.path.read_text())["results"][0])
                        if doc_id not in done else ())
                    done.add(doc_id)
            if p.smpc and cache.has("ema_pi", p.smpc_slug, "pdf"):
                entry = cache.entry("ema_pi", p.smpc_slug, "pdf")
                doc_id = by_path.get(str(entry.path)) or g.document(
                    entry, kind="eu_smpc", source="ema_pi", title=f"{p.product} EU product information (SmPC)",
                    key=p.smpc_slug)
                add(doc_id, product_id, chunk_text.pdf_chunks(pdfs.paragraphs(entry.path)) if doc_id not in done else ())
                done.add(doc_id)
            for doc in regulator_docs(cache, p, sc):
                doc_id = _regulator_document(g, doc, product_id)
                if doc_id not in done:
                    log(f"{p.product}: full text of {doc.title}")
                add(doc_id, product_id, chunk_text.pdf_chunks(pdfs.paragraphs(doc.entry.path))
                    if doc_id not in done else ())
                done.add(doc_id)
            ncts = trials_by_product.get(p.inn, [])
            for nct in ncts:
                entry = cache.entry("ctgov", nct, "json")
                doc_id = by_path.get(str(entry.path))
                if doc_id:
                    add(doc_id, product_id, chunk_text.registry_chunks(json.loads(entry.path.read_text()))
                        if doc_id not in done else ())
                    done.add(doc_id)
            for key in [f"efetch_{n}" for n in ncts] + [f"efetch_{product_search_key(p, sc)}"]:
                if not cache.has("pubmed", key, "xml"):
                    continue
                entry = cache.entry("pubmed", key, "xml")
                for ab in abstract_parse.parse_efetch(entry.path.read_bytes()):
                    doc_id = g.document(entry, kind="publication_abstract", source="pubmed", title=ab.title,
                                        url=f"https://pubmed.ncbi.nlm.nih.gov/{ab.pmid}/", key=f"abstract:{ab.pmid}")
                    add(doc_id, product_id, chunk_text.abstract_chunks(ab.title, ab.sections)
                        if doc_id not in done else ())
                    done.add(doc_id)
    log(f"full text: {len(g.rows.get('passage', {})) - before} passages from {len(done)} documents, for search")


def _guidance(g: Graph, cache: Cache, scopes: Sequence[Scope], log, pdfs: PdfWork) -> None:
    """FDA guidances and EMA guidelines (scope.GUIDANCE): each one a document
    tied to the indications it applies to (GUIDANCE_FOR, whose evidence is
    the document's own title line), and its paragraphs as passages for
    search."""
    n = 0
    for gd in guidance_for(scopes):
        if not cache.has("guidance", gd.key, "pdf"):
            log(f"guidance: {gd.key} is not in the cache (run `designer fetch`)")
            continue
        entry = cache.entry("guidance", gd.key, "pdf")
        doc_id = g.document(entry, kind="guidance", source=f"{gd.agency.lower()}_guidance", title=gd.title,
                            url=gd.url, version=gd.reference, effective_date=gd.date, key=gd.key)
        head = g.passage(doc_id, "structured", "document", guidance_line(gd))
        for sc in scopes:
            if gd.applies(sc):
                g.edge("document", doc_id, "GUIDANCE_FOR", "indication", sc.indication_id, method="curated",
                       passage_id=head, attrs={"agency": gd.agency, "status": gd.status, "about": gd.about})
        for locator, text in chunk_text.pdf_chunks(pdfs.paragraphs(entry.path)):
            g.passage(doc_id, "chunk", locator, text)
            n += 1
    log(f"guidance: {n} passages")


def guidance_line(gd: Guidance) -> str:
    """The title line a guidance document is cited by."""
    kind = "guidance" if gd.agency == "FDA" else "guideline"
    return f"{gd.agency} {gd.status} {kind}, {gd.date} ({gd.reference}): {gd.title}"


def _regulator_document(g: Graph, doc: RegulatorDoc, product_id: str) -> str:
    """The document node of an EMA report or FDA review, linked to its
    decision (FDA) or to the product's application."""
    source = "ema" if doc.agency == "EMA" else "fda_odac" if doc.kind.startswith("odac") else "accessdata"
    doc_id = g.document(doc.entry, kind=doc.kind, source=source,
                        title=doc.title, url=doc.url, key=f"{doc.agency}:{doc.entry.key}")
    head = g.passage(doc_id, "structured", "document", doc.title)
    if doc.decision_id and doc.decision_id in g.rows.get("decision", {}):
        g.edge("decision", doc.decision_id, "HAS_DOCUMENT", "document", doc_id, method="curated", passage_id=head)
    else:
        app = next((a["application_id"] for a in g.rows.get("application", {}).values()
                    if a["agency"] == doc.agency and a["product_id"] == product_id), None)
        if app:
            g.edge("application", app, "HAS_DOCUMENT", "document", doc_id, method="curated", passage_id=head)
    return doc_id


def _comments(g: Graph, con, reader: CommentReader, doc: RegulatorDoc, paragraphs: list[regulator.Passage],
              p: ProductScope, product_id: str, oncology: bool = False):
    """Comment nodes for one regulator document, each with its verbatim quote,
    linked to the trial and the trial's endpoints on the same measurement."""
    trials = {nct: g.trial_names.get(nct) or [nct] for nct in g.rows.get("trial", {})
              if ("product", product_id, "TESTED_IN", "trial", nct) in g.edges}
    trial_eps = [te for te in g.rows.get("trial_endpoint", {}).values() if te["trial_id"] in trials]
    endpoints = g.rows.get("endpoint", {})
    mids = sorted({endpoints[te["endpoint_id"]]["measurement_id"] for te in trial_eps
                   if endpoints.get(te["endpoint_id"], {}).get("measurement_id")})
    measurements: dict[str, list[str]] = {m: [] for m in mids}
    for mid, syn in con.execute("""
            SELECT term_id, synonym FROM vocab.synonyms WHERE dimension = 'measurement' AND term_id IN (SELECT unnest(?))
            UNION ALL SELECT id, label FROM vocab.measurements WHERE id IN (SELECT unnest(?))""", [mids, mids]).fetchall():
        measurements[mid].append(syn)
    found = reader.read(doc, measurements, trials, paragraphs, oncology=oncology)
    if not found:
        return
    # Oncology: the named endpoint judged (PFS, OS, ORR), as the trials of the
    # product name their endpoints.
    named: dict[str, list[str]] = {}
    if oncology:
        nids = sorted({endpoints[te["endpoint_id"]].get("named_endpoint_id") for te in trial_eps
                       if endpoints.get(te["endpoint_id"], {}).get("named_endpoint_id")})
        named = {n: [] for n in nids}
        for nid, syn in con.execute("""
                SELECT term_id, synonym FROM vocab.synonyms WHERE dimension = 'named_endpoint'
                  AND term_id IN (SELECT unnest(?))
                UNION ALL SELECT id, label FROM vocab.named_endpoints WHERE id IN (SELECT unnest(?))""",
                                    [nids, nids]).fetchall():
            named[nid].append(syn)
    doc_id = _regulator_document(g, doc, product_id)
    for c in found:
        pid = g.passage(doc_id, "prose", c.passage.locator, c.passage.text)
        cid = hid("comment", doc_id, c.passage.locator, c.quote)
        extra = {}
        if oncology:
            extra["named_endpoint_id"] = _find_named(c.quote, named) or _find_named(c.passage.text, named)
        g.add("comment", cid, comment_id=cid, product_id=product_id, agency=doc.agency, doc_id=doc_id,
              passage_id=pid, stance=c.stance, point=c.point, quote=c.quote, trial_id=c.trial_id,
              measurement_id=c.measurement_id, method=c.method, model=c.model, **extra)
        g.edge("document", doc_id, "STATES", "comment", cid, method=c.method, passage_id=pid)
        if c.trial_id:
            g.edge("comment", cid, "COMMENTS_ON", "trial", c.trial_id, method=c.method, passage_id=pid)
        for te in trial_eps:
            if c.measurement_id and te["trial_id"] == (c.trial_id or te["trial_id"]) and \
                    endpoints.get(te["endpoint_id"], {}).get("measurement_id") == c.measurement_id and \
                    te["level"] == "primary":
                g.edge("comment", cid, "COMMENTS_ON", "trial_endpoint", te["trial_endpoint_id"], method=c.method,
                       passage_id=pid, confidence=0.6 if c.trial_id is None else 0.9)


def _find_named(text: str, named: dict[str, list[str]]) -> str | None:
    """The named endpoint a text mentions first (acronyms match their case)."""
    best = None
    for nid, names in named.items():
        for n in names:
            if len(n) < 2:
                continue
            flags = 0 if len(n) <= 5 and n.isupper() else re.I
            m = re.search(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", text, flags)
            if m and (best is None or (m.start(), -len(n)) < best[0]):
                best = ((m.start(), -len(n)), nid)
    return best[1] if best else None


@dataclasses.dataclass
class _PubRow:
    """An abstract value in the shape `_place_on_endpoint` reads."""
    row_label: str
    caption: str
    row_group: str | None = None
    locator: str = "abstract"
    column_path: tuple = ()


def _name_variants(name: str) -> set[str]:
    out = {name, name.upper()}
    for n in list(out):
        out |= {n.replace(" ", "-"), n.replace("-", " ")}
    return {n for n in out if len(re.sub(r"[^A-Za-z0-9]", "", n)) >= 4}


def _publications(g: Graph, conformer: Conformer, reader: AbstractReader, cache: Cache, p: ProductScope,
                  scope: Scope, ncts: list[str]) -> None:
    """Per-arm results from the abstracts of the papers that report the
    product's trials, graded `publication`: below the label, the SmPC and the
    registry. Each value is placed on its trial, an arm and (where one fits)
    a registered endpoint, like a label value."""
    abstracts: dict[str, tuple] = {}
    for key in [f"efetch_{n}" for n in ncts] + [f"efetch_{product_search_key(p, scope)}"]:
        if cache.has("pubmed", key, "xml"):
            entry = cache.entry("pubmed", key, "xml")
            for ab in abstract_parse.parse_efetch(entry.path.read_bytes()):
                abstracts.setdefault(ab.pmid, (ab, entry))
    names: dict[str, str] = {}
    for n in ncts:
        trial = g.rows.get("trial", {}).get(n, {})
        for name in [*(g.trial_names.get(n) or []), trial.get("acronym")]:
            for v in _name_variants(name or ""):
                names.setdefault(v, n)
        names[n] = n
    arm_terms = tuple(x for x in (p.inn, *p.codes, (p.fda_brand or "").lower()) if x)
    trial_eps = g.rows.get("trial_endpoint", {})
    endpoints = g.rows.get("endpoint", {})
    arms = g.rows.get("arm", {})

    def linked_trials(ab) -> tuple[list[str], str]:
        linked = [n for n in ab.nct_ids if n in ncts]
        if linked:
            return linked, "abstract_nct"
        # No registry number printed: a trial named in the title.
        return sorted({n for name, n in names.items()
                       if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", ab.title)}), "abstract_title"

    reader.prefetch([(ab, names) for _, (ab, _) in sorted(abstracts.items())
                     if ab.reports_a_trial and linked_trials(ab)[0]])
    for pmid, (ab, entry) in sorted(abstracts.items()):
        linked, how = linked_trials(ab)
        if not linked:
            continue
        doc = g.document(entry, kind="publication_abstract", source="pubmed", title=ab.title,
                         url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", key=f"abstract:{pmid}")
        g.add("publication", pmid, pmid=pmid, title=ab.title, journal=ab.journal, pub_date=ab.pub_date, doc_id=doc)
        title_pid = g.passage(doc, "prose", "title", ab.title)
        for n in linked:
            g.edge("publication", pmid, "ABOUT_TRIAL", "trial", n, method=how, passage_id=title_pid,
                   attrs={"reports_results": ab.reports_a_trial})
            # The registry's reference list may have linked them first: keep its
            # reference type, and add whether the abstract was read for results.
            e = g.edges[("publication", pmid, "ABOUT_TRIAL", "trial", n)]
            e["attrs"] = json.dumps({**json.loads(e["attrs"] or "{}"), "reports_results": ab.reports_a_trial},
                                    sort_keys=True)
        if not ab.reports_a_trial:
            continue  # a review, a post hoc or pooled analysis: kept as a publication, not read for numbers
        if scope.oncology and len(linked) == 1:
            _abstract_effects(g, conformer, doc, pmid, ab, linked[0], p, scope)
        for v in reader.read(ab, names, arm_terms):
            nct = v.trial if v.trial is not None else (linked[0] if len(linked) == 1 else None)
            if nct not in linked:
                continue
            weeks = set(re.findall(r"\bweeks?\s+(\d+)", v.measured, re.I))
            row = _PubRow(v.measured, f"Week {next(iter(weeks))}" if len(weeks) == 1 else "")
            te_id, method, conf = _place_on_endpoint(conformer, g, nct, row, trial_eps, endpoints, scope,
                                                     source="publication", prefer_text=v.population or "")
            if method == "unplaced:no_measurement" and _PRIMARY_NAMED_RE.search(v.measured):
                # "the primary outcome occurred in 85 patients (38%)": the
                # trial's one registered primary endpoint, if it has just one.
                primary = [te for te in trial_eps.values() if te["trial_id"] == nct and te["level"] == "primary"]
                if len(primary) == 1:
                    te_id, method, conf = primary[0]["trial_endpoint_id"], "named primary endpoint", 0.7
            if method == "unplaced:no_measurement":
                continue  # nausea, gene expression, baseline scores: nothing an endpoint measures
            pid = g.passage(doc, "prose", f"abstract sentence {hid(v.quote)[:8]}", v.quote)
            arm_id = _label_arm(g, arms, nct, v.arm, v.population, p)
            shown = f"{v.value}%" if v.unit == "%" else v.value
            if v.count is not None:
                shown += f" ({v.count}{' of ' + str(v.n) if v.n else ''})"
            rid = hid("result", "publication", pmid, nct, v.arm, v.population, v.measured, v.value)
            g.add("result", rid, result_id=rid, trial_id=nct, trial_endpoint_id=te_id, arm_id=arm_id,
                  source="publication", row_label=v.measured, statistic="abstract", value_text=shown,
                  value_num=v.value_num, unit="%" if v.unit == "%" else v.unit, n=v.n, passage_id=pid,
                  link_method=method, link_confidence=conf)
            if scope.oncology:  # compared with the registry like with like, as label statistics are
                g.rows["result"][rid]["estimate"] = "proportion" if v.unit == "%" else "other"
            g.edge("document", doc, "REPORTS", "result", rid, method=v.method, passage_id=pid,
                   attrs={"pmid": pmid})


# An arm made for a subgroup or a second analysis: "placebo [former smokers]".
_SUBGROUP_ARM_RE = re.compile(r"\[[^\]]*(?:smokers|subgroup|estimand|population)\]$", re.I)
_PRIMARY_NAMED_RE = re.compile(r"\bprimary (?:outcome|end ?point)\b(?!s)", re.I)


def _label_arm(g: Graph, arms: dict, nct: str, arm_name: str, subgroup: str | None, p: ProductScope) -> str:
    """The registry results group a label column reports on, or a label-only
    arm. A column for a subgroup ("<30 kg") is never merged into the whole arm,
    and neither is a "Difference vs. placebo" column."""
    role = arm_role(arm_name)
    if role != "difference" and subgroup is None:
        want = arm_key(arm_name, p.fda_brand, p.inn)
        best, best_score = None, 0.0
        for a in arms.values():
            # Placebo only ever matches placebo: "Placebo + TCS/TCI" shares
            # more words with "Nemolizumab + TCS/TCI" than with "Placebo".
            if a["trial_id"] != nct or a["role"] != role or _SUBGROUP_ARM_RE.search(a["title"]):
                continue  # "placebo [former smokers]" is a subgroup's column, never the whole arm
            have = arm_key(a["title"], p.fda_brand, p.inn)
            score = len(want & have) / max(1, len(want | have))
            if score > best_score:
                best, best_score = a, score
        if best is not None and best_score >= 0.5:
            return best["arm_id"]
        # "Placebo + TCS" on the label, "Placebo qw" in the registry: a trial
        # with a single placebo group has only one place for it.
        if role == "placebo":
            placebos = [a for a in arms.values() if a["trial_id"] == nct and a["role"] == "placebo"
                        and not _SUBGROUP_ARM_RE.search(a["title"])]
            if len(placebos) == 1:
                return placebos[0]["arm_id"]
        # "NUCALA" on the label, "Mepolizumab 100 mg" in the registry: the one
        # registry group that names the drug, when the label names no dose.
        elif _norm(arm_name) in {_norm(p.fda_brand), _norm(p.inn)}:
            named = [a for a in arms.values() if a["trial_id"] == nct and a["role"] == role
                     and p.inn.lower() in a["title"].lower() and not _SUBGROUP_ARM_RE.search(a["title"])]
            if len(named) == 1:
                return named[0]["arm_id"]
    title = f"{arm_name} [{subgroup}]" if subgroup else arm_name
    arm_id = hid("arm", nct, _norm(title))
    return g.add("arm", arm_id, arm_id=arm_id, trial_id=nct, title=title, role=role)


_PEDIATRIC_RE = re.compile(r"\b(pediatric|paediatric|adolescent)", re.I)
_CI_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*%?\s*,\s*(-?\d+(?:\.\d+)?)\s*%?\s*\)")


def _caption_subgroup(caption: str, trial_max_age: float | None) -> str | None:
    """A table "in Pediatric Patients 12 Years of Age and Older" from a trial
    that also enrolled adults reports an age subgroup, not the whole arm."""
    caption = caption or ""
    if re.search(r"\badults?\b", caption, re.I):
        return None  # "in Adult and Pediatric Subjects 12 Years of Age and Older": the whole trial
    if _PEDIATRIC_RE.search(caption) and (trial_max_age is None or trial_max_age >= 18):
        return "pediatric subgroup"
    return None


def _ci(text: str) -> tuple[float, float] | None:
    m = _CI_RE.search(text or "")
    return (float(m.group(1)), float(m.group(2))) if m else None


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


_SUBPOPULATION_RE = re.compile(
    r"\b(sub-?groups?|sub-?populations?|severe pruritus population|participants with (?:a )?baseline)\b", re.I)


def _population(text: str) -> str | None:
    """The population a registered outcome is restricted to, from its title:
    "Adolescents: ...", "...: Severe Pruritus Population". None for the main or
    intent-to-treat population."""
    if _PEDIATRIC_RE.search(text):
        return "pediatric subgroup"
    if _SUBPOPULATION_RE.search(text):
        return "subpopulation"
    return None


_WEEK_RE = re.compile(r"\b(?:Weeks?\s*|W)(\d+)\b(?!\s*[-–]\s*\d)", re.I)


def _week(v) -> str | None:
    """The timepoint a table value reports. From the caption ("... at Week
    16"), never from the row's numbers ("≥4-point improvement" is not week 4);
    a caption naming two weeks ("at Week 16 and 52") gives none. An SmPC
    column ("Week 52") or row ("IGA 0/1 at week 32") that names one week wins."""
    smpc = v.locator.startswith("SmPC")
    if smpc:
        at_week = re.search(r"\bat weeks?\s+\d+", v.row_label, re.I)
        for text in (" ".join(v.column_path), at_week.group(0) if at_week else ""):
            weeks = set(_WEEK_RE.findall(text))
            if len(weeks) == 1:
                return weeks.pop()
            if weeks:
                return None
    group_weeks = set(re.findall(r"\bWeeks?\s+(\d+)", v.row_group or "", re.I))
    if len(group_weeks) == 1:
        return group_weeks.pop()  # "Post-bronchodilator FEV1 at Week 52" under "at Weeks 12 and 52"
    weeks = set(re.findall(r"\bWeeks?\s+(\d+)", f"{v.row_group or ''} {v.caption}", re.I if smpc else 0))
    return weeks.pop() if len(weeks) == 1 else None


# A row label that names only a statistic, so the caption says what it measures.
_GENERIC_ROW_RE = re.compile(r"(?:\s|[(),:%±/.]|ls|least squares?|mean|median|change|from|baseline|se|sd|95|ci|"
                             r"difference|vs|placebo|n|value|rate|ratio|ml|l|mg|points?)*", re.I)


def _leading_number(text: str) -> float | None:
    """61 from "61 (25, 97)": an estimate with its interval."""
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*\(", text or "")
    return float(m.group(1)) if m else None


def _form_family(form: str | None) -> str | None:
    """Forms a table row and a registered endpoint must share: a time to an
    event, a rate of events. Everything else is too loosely conformed on both
    sides ("Subjects Achieving at Least 75% Reduction") to rule a match out."""
    return {"time_to_event": "time", "event_rate": "rate", "event_count": "rate"}.get(form or "")


_VARIANT_RE = re.compile(r"\b(?:revised|modified|rIGA|barely perceptible)\b", re.I)
# "in former or current smokers" is everyone: the overall population.
_EVERYONE_RE = re.compile(r"\b(?:former|current) (?:or|and) (?:former|current) smokers\b|\boverall population\b", re.I)
_POPULATION_WORDS_RE = re.compile(r"\b(former|current) smokers\b|\beosinophil|\btreatment[- ]policy\b", re.I)


def _place_on_endpoint(conformer, g, nct, v, trial_eps, endpoints, scope, population=None, source="label",
                       prefer_text: str | None = None):
    row = conformer.conform(nct, source, v.row_label, None, v.caption, scope.ta_id)
    measurement = getattr(row, "measurement_id", None)
    from_caption = False
    if not measurement and _GENERIC_ROW_RE.fullmatch(v.row_label):
        # "LS Mean (95% CI)" under "Table 2. ... Change from Baseline in FEV1
        # AUC0-12h at Week 12": the caption names what the rows measure.
        caption = re.sub(r"^\s*Table\s+\d+[.:]?\s*", "", v.caption or "")
        row = conformer.conform(nct, source, f"{v.row_group or ''} {caption}".strip(), None, v.caption, scope.ta_id)
        measurement = getattr(row, "measurement_id", None)
        from_caption = True
    if not measurement:
        return None, "unplaced:no_measurement", 0.0
    form = getattr(row, "form_id", None) if getattr(row, "form_match_method", None) == "exact" else None
    tp = _week(v)
    if tp is None and _WEEK_RE.search(f"{v.row_label} {v.row_group or ''} {v.caption}"):
        return None, "unplaced:no_single_timepoint", 0.0
    # No week named at all ("Annualized Rate of Moderate or Severe
    # Exacerbations"): the trial's whole treatment period. Place it only where
    # the trial has a single registered endpoint that fits.
    any_week = tp is None
    drop = {tp} if tp else set()
    want = number_tokens(_CI_LABEL_RE.sub(" ", v.row_label), drop)
    # "Peak Pruritus NRS (≥4-point improvement)" fits the ≥4-point responder
    # better than "Time to ≥4-point reduction": same numbers, different criterion.
    want_criterion = _criterion(parse_threshold_components(v.row_label))
    # When the caption named the measurement, its words pick between two
    # registered FEV1 endpoints at the same week (AUC0-12h, not evening trough).
    context = number_tokens(v.caption or "") if from_caption else set()
    scored = []
    for te in trial_eps.values():
        if te["trial_id"] != nct:
            continue
        ep = endpoints.get(te["endpoint_id"], {})
        if ep.get("measurement_id") != measurement:
            continue
        # "Median time to first exacerbation" is not the exacerbation rate.
        if _form_family(form) != _form_family(ep.get("form_id")) and None not in (_form_family(form),
                                                                                 _form_family(ep.get("form_id"))):
            continue
        if not any_week and _timepoint_value(ep.get("timepoint")) != tp:
            continue
        have = number_tokens(te["registered_text"], drop)
        have_criterion = _criterion(ep.get("threshold_components"))
        criterion_differs = bool(want_criterion) and want_criterion != have_criterion
        if source == "publication" and want_criterion < have_criterion:
            criterion_differs = False  # an abstract's "vIGA-AD 0 or 1" leaves out the "≥2-point reduction"
        # The row's numbers (75 in EASI-75) must appear in the registered title,
        # unless the parsed criteria already agree ("IGA 0 or 1" against "IGA
        # Success", whose definition is in the description).
        if not want <= have and (criterion_differs or not want_criterion):
            continue
        # A whole-trial label column belongs on the main-population outcome, an
        # adolescent table on the adolescent one.
        population_differs = _population(te["registered_text"]) != (
            population if population == "pediatric subgroup" else None)
        # A publication's "among former smokers" belongs on the registered
        # outcome that says so; its overall result on one that names no such group.
        if prefer_text is not None:
            text = f"{te['registered_text']} {te.get('description') or ''}".lower()
            population_differs = population_differs or (
                prefer_text.lower() not in _EVERYONE_RE.sub(" ", text) if prefer_text
                else bool(_POPULATION_WORDS_RE.search(_EVERYONE_RE.sub(" ", text))))
        # "Revised IGA 0/1" (ROCKET's primary) is a variant of the scale that a
        # plain "vIGA-AD score of 0 or 1" does not name.
        variant_differs = bool(_VARIANT_RE.search(te["registered_text"])) and not _VARIANT_RE.search(v.row_label)
        scored.append((criterion_differs, population_differs, variant_differs, -len(context & have),
                       len(have - want), te["level"] != "primary", te["trial_endpoint_id"]))
    if not scored:
        return None, "unplaced:no_registered_match", 0.0
    scored.sort()
    if len(scored) > 1 and scored[0][:6] == scored[1][:6]:
        return None, "unplaced:ambiguous", 0.0
    if any_week:
        return scored[0][6], "measurement+threshold (no week named)", 0.6
    return scored[0][6], "measurement+timepoint+threshold", 0.9 if len(scored) == 1 else 0.7


def _write(con, g: Graph) -> None:
    """Every row in one statement per table: a column of values per column
    (`unnest`), which DuckDB loads in bulk; row-by-row inserts took half the build."""
    tables = [(f"graph.{t}", list(rows.values())) for t, rows in g.rows.items()]
    tables.append(("graph.edge", list(g.edges.values())))
    for table, rows in tables:
        if not rows:
            continue
        cols = list(dict.fromkeys(c for r in rows for c in r))  # oncology rows carry more columns
        con.execute(f"INSERT INTO {table} ({', '.join(cols)}) SELECT {', '.join('unnest(?)' for _ in cols)}",
                    [[r.get(c) for r in rows] for c in cols])
