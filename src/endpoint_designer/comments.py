"""Regulator comments: what the CHMP or FDA said about an endpoint, quoted.

For each product, every passage of its EMA assessment reports (and, on the
laptop where they were fetched, its FDA review PDFs) that names an endpoint
and judges something is read by the configured `extract` model, or by the
rules baseline when no model is configured. A comment is kept only when its
quote is found verbatim in the passage, so a weak model costs comments, never
correctness.

Model answers are cached under cache/llm/ by a hash of the request, so a
rebuild costs nothing and runs offline. `--offline` makes no model calls: a
passage with no cached answer is skipped.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import llm, spend
from .cache import Cache, CacheEntry
from .parse import regulator
from .parse import smpc as smpc_parse
from .scope import ProductScope, Scope

STANCES = ("accepted", "concern", "requested_change", "neutral")

TRIAGE_TOOL = {
    "name": "triage_passage",
    "description": "Say whether the passage gives the regulator's own judgement about an efficacy endpoint.",
    "input_schema": {
        "type": "object",
        # Who speaks comes first: a small model that names the speaker before
        # answering stops calling a description of the study a judgement.
        "properties": {
            "who_judges": {"type": "string", "enum": ["regulator", "applicant", "nobody"],
                           "description": "who gives a view on an endpoint here: regulator (the CHMP, the FDA "
                                          "reviewer, or 'it is agreed', 'is considered acceptable', 'is not "
                                          "endorsed'); applicant (the MAH or sponsor); nobody (the passage only "
                                          "describes the study's design, conduct or results)"},
            "relevant": {"type": "boolean",
                         "description": "true only when who_judges is regulator and the view is about an "
                                        "efficacy endpoint: its choice, definition, validity, clinical "
                                        "relevance, analysis or result"},
        },
        "required": ["who_judges", "relevant"],
    },
}

TRIAGE_SYSTEM = (
    "You sort passages from regulatory assessment reports (EMA CHMP, FDA reviews). Answer relevant=true only "
    "when the regulator itself gives a view on an efficacy endpoint, for example: 'The co-primary endpoints "
    "are considered appropriate by the CHMP.' or 'The choice of EASI-75 as key secondary endpoint is "
    "endorsed.' Answer relevant=false for anything that only describes what was done or found, for example: "
    "'Study drug was given every 2 weeks for 52 weeks.' or 'At week 16, 38% of patients achieved IGA 0/1.' "
    "and for the applicant's own claims."
)

EXTRACT_TOOL = {
    "name": "record_regulator_comment",
    "description": "Record the regulator's judgement about an efficacy endpoint in this passage, if there is one.",
    "input_schema": {
        "type": "object",
        "properties": {
            "is_regulator_judgement": {
                "type": "boolean",
                "description": "true only when the passage states the regulator's own view (not the "
                               "applicant's description) of an efficacy endpoint"},
            "stance": {"type": "string", "enum": list(STANCES),
                       "description": "accepted: agreed, endorsed, considered appropriate or relevant; "
                                      "concern: questioned, not endorsed, a limitation; requested_change: the "
                                      "regulator asked for a change, analysis or wording; neutral: otherwise"},
            "measurement": {"type": ["string", "null"],
                            "description": "the id of the measurement the judgement is about, from the list given, "
                                           "or null"},
            "trial": {"type": ["string", "null"],
                      "description": "the trial it is about, exactly as named in the list given, or null when it "
                                     "covers the programme"},
            "point": {"type": "string", "description": "the regulator's point in one plain sentence"},
            "quote": {"type": "string",
                      "description": "the sentence or sentences of the passage that state it, copied exactly"},
        },
        "required": ["is_regulator_judgement", "stance", "point", "quote"],
    },
}

SYSTEM = (
    "You read passages from regulatory documents (EMA CHMP assessment reports and FDA reviews) and record "
    "what the regulator itself concluded about efficacy endpoints. Report only the regulator's own judgement, "
    "never the applicant's claims or a plain description of the study. Copy the quote exactly from the passage."
)


@dataclass
class RegulatorDoc:
    entry: CacheEntry
    agency: str  # EMA | FDA
    kind: str  # epar | variation_report | review | approval_letter
    title: str
    url: str
    decision_id: str | None = None  # FDA: the action the document belongs to


@dataclass
class Comment:
    passage: regulator.Passage
    stance: str
    point: str
    quote: str
    measurement_id: str | None
    trial_id: str | None
    method: str  # rules | llm_extract
    model: str


@dataclass
class Stats:
    passages: int = 0
    candidates: int = 0
    kept: int = 0
    dropped_quote: int = 0
    skipped_offline: int = 0
    skipped_budget: int = 0  # passages not read: the run's model budget ran out
    triaged_out: int = 0  # passages the triage model said hold no judgement on an endpoint
    by_doc: dict[str, int] = field(default_factory=dict)


class CommentReader:
    """Reads one product's regulator documents into comments."""

    def __init__(self, cache: Cache, *, offline: bool = False, model: str | None = None,
                 log: Callable[[str], None] = lambda _m: None, estimate=None):
        self.cache = cache
        self.offline = offline
        self.log = log
        self.extract = _configured("extract", model)
        # A triage model on its own (a small local one) filters the rules
        # baseline's candidates; beside an extract model it filters the
        # model's, saving the larger model's calls.
        self.triage = _configured("triage", None) if _role_set("triage") else None
        if self.triage is not None and self.triage.is_rules:
            self.triage = None
        self._extract = llm.CachedModel(self.extract, cache, offline=offline, log=log, estimate=estimate)
        self._triage = (llm.CachedModel(self.triage, cache, offline=offline, log=log, estimate=estimate)
                        if self.triage else None)
        self.stats = Stats()
        self._lock = threading.Lock()

    def describe(self) -> str:
        s = f"extract: {self.extract.describe()}"
        return s + (f"; triage: {self.triage.describe()}" if self.triage else "")

    def read(self, doc: RegulatorDoc, measurements: dict[str, list[str]], trials: dict[str, list[str]],
             passages: list[regulator.Passage] | None = None, oncology: bool = False) -> list[Comment]:
        """Comments in `doc`; `passages` are its `regulator.pdf_passages`, when
        already read. The model reads several passages at once. `oncology`
        reads oncology endpoint names and doubts (rules)."""
        if passages is None:
            passages = regulator.pdf_passages(doc.entry.path.read_bytes())
        self.stats.passages += len(passages)
        rules = self.extract.is_rules

        def judge(ps: regulator.Passage) -> Comment | None:
            if not rules:
                return self._model(doc, ps, measurements, trials)
            if self.triage is not None and not self._triaged_in(doc, ps):
                return None
            return self._rules(ps, measurements, trials, oncology)

        candidates = [ps for ps in passages
                      if (regulator.is_regulator_judgement if rules else regulator.is_candidate)(ps.text, oncology)]
        self.stats.candidates += len(candidates)
        model = self._triage if rules else self._extract
        found = model.map(judge, candidates) if model is not None else [judge(ps) for ps in candidates]
        out = [c for c in found if c is not None]
        self.stats.kept += len(out)
        self.stats.by_doc[doc.title] = len(out)
        self.stats.skipped_offline = self._extract.skipped_offline + (self._triage.skipped_offline
                                                                      if self._triage else 0)
        self.stats.skipped_budget = self._extract.skipped_budget + (self._triage.skipped_budget
                                                                    if self._triage else 0)
        return out

    def _count(self, name: str) -> None:
        with self._lock:
            setattr(self.stats, name, getattr(self.stats, name) + 1)

    # ── rules baseline ────────────────────────────────────────────────────

    def _rules(self, ps, measurements, trials, oncology: bool = False) -> Comment | None:
        quote = regulator.judgement_sentence(ps.text, oncology)
        stance = regulator.rules_stance(quote, oncology)
        if stance == "neutral":
            return None  # no judgement the rules can name: leave it to a model
        measurement = _find_measurement(quote, measurements) or _find_measurement(ps.text, measurements)
        trial = _find_trial(ps.text, trials)
        if not measurement and not trial:
            return None  # about neither an endpoint of ours nor a trial: background, not precedent
        return Comment(ps, stance, quote, quote, measurement, trial, "rules", "rules")

    # ── model ─────────────────────────────────────────────────────────────

    def _triaged_in(self, doc, ps) -> bool:
        """The triage model's yes. No answer (offline with nothing cached, or
        a failed call) keeps the passage: triage only ever removes."""
        ans = self._triage.ask(system=TRIAGE_SYSTEM, prompt=_triage_prompt(doc, ps), tool=TRIAGE_TOOL, max_tokens=100)
        if triage_answer(ans) is False:
            self._count("triaged_out")
            return False
        return True

    def _model(self, doc, ps, measurements, trials) -> Comment | None:
        if self.triage is not None and not self._triaged_in(doc, ps):
            return None
        ans = self._extract.ask(system=SYSTEM, prompt=_extract_prompt(doc, ps, measurements, trials),
                                tool=EXTRACT_TOOL, max_tokens=800)
        if not ans or not ans.get("is_regulator_judgement"):
            return None
        quote = str(ans.get("quote") or "")
        if not regulator.quote_in(quote, ps.text):
            self._count("dropped_quote")
            return None
        stance = ans.get("stance") if ans.get("stance") in STANCES else "neutral"
        m = ans.get("measurement")
        trial = ans.get("trial")
        nct = next((n for n, names in trials.items() if trial in names), None) if trial else None
        return Comment(ps, stance, str(ans.get("point") or quote), quote,
                       m if m in measurements else None, nct, "llm_extract", self.extract.model)


# Two passages whose answers are known, for `designer models --check`.
CHECK_PASSAGES = (
    ("Evaluation of the mean percent change from baseline in EASI score at Week 16 is therefore agreed by the "
     "CHMP.", True),
    ("Patients were randomised 1:1:1 to receive upadacitinib 15 mg, upadacitinib 30 mg or placebo once daily.",
     False),
)


def triage_answer(ans: dict | None) -> bool | None:
    """A triage reply as yes or no, None when there is none. A passage where
    nobody but the regulator could be judging is a no, whatever `relevant` says."""
    if not ans:
        return None
    rel = ans.get("relevant")
    rel = rel if isinstance(rel, bool) else str(rel).strip().lower() in ("true", "yes", "1")
    who = str(ans.get("who_judges") or "regulator").strip().lower()
    return rel and who == "regulator"


def check_model(cfg: llm.ModelConfig) -> list[tuple[str, bool, object, float, dict | None, spend.Usage]]:
    """Ask the model to triage each check passage, uncached: (passage, expected
    answer, its answer or the error, seconds, its raw reply, its tokens)."""
    import time

    out = []
    for text, expected in CHECK_PASSAGES:
        t0 = time.monotonic()
        ans = None
        usage = spend.Usage()
        try:
            ans = llm.call_tool(cfg, system=TRIAGE_SYSTEM, prompt=f"EMA document: check\n\nPassage (p.1):\n{text}",
                                tool=TRIAGE_TOOL, max_tokens=100, timeout=60, usage=usage)
            got = triage_answer(ans)
        except llm.LLMError as exc:
            got = exc
        out.append((text, expected, got, time.monotonic() - t0, ans, usage))
    return out


def _role_set(role: str) -> bool:
    import os

    e = {**llm._dotenv(), **os.environ}
    r = role.upper()
    return any(e.get(k) for k in (f"DESIGNER_LLM_MODEL_{r}", f"DESIGNER_LLM_{r}_BASE_URL"))


def _configured(role: str, model: str | None) -> llm.ModelConfig:
    """The role's model, or `rules` when none is configured. A model is used
    only when asked for, by --model or a DESIGNER_LLM_* setting: an
    ANTHROPIC_API_KEY that happens to be set doesn't opt a build into
    hundreds of calls (it is still used as the key once opted in)."""
    import os

    e = {**llm._dotenv(), **os.environ}
    # Settings for another role don't opt this one in: a local triage model
    # alone must not send extraction to Anthropic on an ANTHROPIC_API_KEY.
    others = tuple(x for r in llm.ROLES if r != role
                   for x in (f"DESIGNER_LLM_{r.upper()}_", f"DESIGNER_LLM_MODEL_{r.upper()}"))
    if model is None and not any(k.startswith("DESIGNER_LLM_") and not k.startswith(others) and v
                                 for k, v in e.items()):
        return llm.config_for(role, llm.RULES)
    cfg = llm.config_for(role, model)
    if not cfg.is_rules and cfg.provider == "anthropic" and not cfg.api_key:
        return llm.config_for(role, llm.RULES)
    return cfg


def _triage_prompt(doc: RegulatorDoc, ps: regulator.Passage) -> str:
    return f"{doc.agency} document: {doc.title}\n\nPassage ({ps.locator}):\n{ps.text[:2500]}"


def _extract_prompt(doc, ps, measurements, trials) -> str:
    ms = "\n".join(f"- {mid}: {', '.join(names[:4])}" for mid, names in sorted(measurements.items()))
    ts = "\n".join(f"- {names[0]}" + (f" (also {', '.join(names[1:3])})" if len(names) > 1 else "")
                   for names in trials.values())
    return (f"{doc.agency} document: {doc.title}\n\n"
            f"Measurements (use the id):\n{ms or '- none'}\n\nTrials:\n{ts or '- none'}\n\n"
            f"Passage ({ps.locator}):\n{ps.text}")


def _find_measurement(text: str, measurements: dict[str, list[str]]) -> str | None:
    best = None
    for mid, names in measurements.items():
        for n in names:
            if len(n) < 3:
                continue
            m = re.search(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", text, re.I)
            if m and (best is None or (m.start(), -len(n)) < best[0]):
                best = ((m.start(), -len(n)), mid)
    return best[1] if best else None


def _find_trial(text: str, trials: dict[str, list[str]]) -> str | None:
    hits = smpc_parse.trial_for_path((text,), "", trials)[0]
    return hits


# ── which documents a product has ─────────────────────────────────────────

EMA_DOCUMENTS = "https://www.ema.europa.eu/en/documents/{path}"


def ema_report_key(path: str) -> str:
    return Path(path).stem


def regulator_docs(cache: Cache, p: ProductScope, scope: Scope) -> list[RegulatorDoc]:
    out: list[RegulatorDoc] = []
    for path in p.ema_reports:
        key = ema_report_key(path)
        if cache.has("ema_report", key, "pdf"):
            if path.startswith("assessment-report/"):
                kind, title = "epar", f"{p.product} EMA public assessment report"
            elif path.startswith("medicine-qa/"):
                # A withdrawn application: what the CHMP thought when it was withdrawn.
                kind, title = "withdrawal_qa", f"{p.product} EMA questions and answers on the withdrawal"
            elif path.startswith("withdrawal-report/"):
                # The CHMP's assessment as it stood when the application was withdrawn.
                kind, title = "withdrawal_report", f"{p.product} EMA withdrawal assessment report"
            else:
                kind, title = "variation_report", f"{p.product} EMA assessment report {_procedure(key)}"
            out.append(RegulatorDoc(cache.entry("ema_report", key, "pdf"), "EMA", kind, title,
                                    EMA_DOCUMENTS.format(path=path)))
    # FDA advisory committee documents (www.fda.gov/media, fetched by `designer fetch`).
    from .sources.fetch import FDA_MEDIA, fda_meeting_key

    for date, kind, media in p.fda_meetings:
        key = fda_meeting_key(p, date, kind)
        if cache.has("fda_odac", key, "pdf"):
            title = {"briefing": "FDA briefing document", "minutes": "final summary minutes"}.get(kind, kind)
            out.append(RegulatorDoc(cache.entry("fda_odac", key, "pdf"), "FDA", f"odac_{kind}",
                                    f"ODAC {date} ({p.fda_brand or p.product}): {title}", FDA_MEDIA.format(id=media)))
    # FDA reviews, fetched on the laptop by scripts/fetch_fda_reviews.py.
    manifest_path = cache.root / "fda" / "manifest.json"
    if p.fda_brand and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for rel, m in sorted(manifest.items()):
            if (m.get("brand") != p.fda_brand or m.get("indication") != scope.indication_id
                    or not rel.lower().endswith(".pdf")):
                continue
            path = cache.root / "fda" / rel
            if not path.exists():
                continue
            entry = CacheEntry("fda", rel, path, m.get("url", ""), m.get("sha256", ""), m.get("fetched_at", ""))
            kind = "approval_letter" if m.get("doc_type") == "Letter" else "review"
            sub = re.match(r"^(ORIG|SUPPL)(\d+)$", m.get("submission", ""))
            dec = None
            if sub:
                from .build import hid

                dec = hid("decision", m["application"], sub.group(1), sub.group(2))
            out.append(RegulatorDoc(entry, "FDA", kind, f"{p.fda_brand} {m.get('application')} "
                                    f"{m.get('submission')} {Path(rel).name}", m.get("url", ""), dec))
    return out


def _procedure(key: str) -> str:
    m = re.search(r"(ii|x|p46|vr)-(\d+)(?:-g)?", key)
    return f"{m.group(1).upper()}/{m.group(2)}" if m else key
