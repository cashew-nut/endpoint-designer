"""Fetch everything a scope needs into the cache. The only networked code.

Order matters: the FDA label says which trials to fetch (the NCT ids it cites
in the indication's section) and which application to look up in Drugs@FDA.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..cache import Cache
from ..http import FetchError, Http
from ..parse.label import parse_label
from ..scope import ProductScope, Scope

OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"
OPENFDA_DRUGSFDA = "https://api.fda.gov/drug/drugsfda.json"
CTGOV_STUDY = "https://clinicaltrials.gov/api/v2/studies/{nct}"
EMA_PRODUCT_INFORMATION = "https://www.ema.europa.eu/en/documents/product-information/{slug}-epar-product-information_en.pdf"
EMA_DOCUMENTS = "https://www.ema.europa.eu/en/documents/{path}"
EMA_MEDICINES = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines-report_en.xlsx"
EUTILS_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EUTILS_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
EUTILS_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

@dataclass
class FetchReport:
    fetched: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)

def label_key(p: ProductScope) -> str:
    return p.fda_brand.lower()

def fda_applications(cache: Cache, p: ProductScope) -> list[str]:
    """The label's applications, then any the curated approving actions name."""
    apps: list[str] = []
    if p.fda_brand:
        apps += cache.read_json("openfda_label", label_key(p))["results"][0].get("openfda", {}).get(
            "application_number", [])
    for s in p.fda_submissions:
        if s.application and s.application not in apps:
            apps.append(s.application)
    return apps

def scope_trial_ids(cache: Cache, scope: Scope) -> dict[str, list[str]]:
    """product -> NCT ids its FDA label cites in the scope indication's
    sections, then the curated trials no label cites."""
    out: dict[str, list[str]] = {}
    for p in scope.products:
        ncts: list[str] = []
        if p.fda_brand:
            label = cache.read_json("openfda_label", label_key(p))["results"][0]
            parsed = parse_label(label)
            secs = {s.number for s in parsed.sections_for(scope.indication_terms)}
            for c in parsed.citations:
                if c.section in secs and c.nct_id not in ncts:
                    ncts.append(c.nct_id)
        ncts += [n for n in p.trials if n not in ncts]
        out[p.inn] = ncts
    return out

def ema_pdf(http: Http, url: str, log: Callable[[str], None], tries: int = 4, wait: float = 30.0):
    """GET an EMA PDF. When EMA is rate-limiting it can answer 200 with a
    "Sorry" page instead of the PDF; wait and try again before giving up."""
    for attempt in range(tries):
        resp = http.get(url)
        if resp.content.startswith(b"%PDF"):
            return resp
        if attempt + 1 < tries:
            log(f"EMA sent a page, not the PDF ({url}); waiting {wait * (attempt + 1):.0f} s")
            time.sleep(wait * (attempt + 1))
    raise FetchError(f"EMA sent a page, not the PDF, for {url}; re-run `designer fetch` later")


def fetch_scope(
    scope: Scope,
    cache: Cache,
    http: Http | None = None,
    refresh: bool = False,
    log: Callable[[str], None] = lambda _m: None,
) -> FetchReport:
    http = http or Http()
    report = FetchReport()

    def want(source: str, key: str, ext: str) -> bool:
        if refresh or not cache.has(source, key, ext):
            return True
        report.cached.append(f"{source}/{key}")
        return False

    def put(source, key, ext, resp):
        cache.put(source, key, ext, resp.content, resp.url)
        report.fetched.append(f"{source}/{key}")
        log(f"fetched {source}/{key}")

    for p in scope.products:
        if p.fda_brand and want("openfda_label", label_key(p), "json"):
            put("openfda_label", label_key(p), "json",
                http.get(OPENFDA_LABEL, {"search": f'openfda.brand_name:"{p.fda_brand}"', "limit": 1}))
        for app in fda_applications(cache, p):
            if want("openfda_drugsfda", app, "json"):
                put("openfda_drugsfda", app, "json",
                    http.get(OPENFDA_DRUGSFDA, {"search": f"application_number:{app}", "limit": 1}))

    if want("ema", "medicines_report", "xlsx"):
        put("ema", "medicines_report", "xlsx", http.get(EMA_MEDICINES))
    # The EU SmPC (product information), for the efficacy tables in 5.1.
    for p in scope.products:
        if p.smpc and want("ema_pi", p.smpc_slug, "pdf"):
            put("ema_pi", p.smpc_slug, "pdf", ema_pdf(http, EMA_PRODUCT_INFORMATION.format(slug=p.smpc_slug), log))
        # EMA assessment reports, for the CHMP's comments on endpoints.
        for path in p.ema_reports:
            key = Path(path).stem
            if want("ema_report", key, "pdf"):
                put("ema_report", key, "pdf", ema_pdf(http, EMA_DOCUMENTS.format(path=path), log))

    for ncts in scope_trial_ids(cache, scope).values():
        for nct in ncts:
            if want("ctgov", nct, "json"):
                put("ctgov", nct, "json", http.get(CTGOV_STUDY.format(nct=nct)))
            if want("pubmed", f"esearch_{nct}", "json"):
                put("pubmed", f"esearch_{nct}", "json",
                    http.get(EUTILS_ESEARCH, {"db": "pubmed", "term": f"{nct}[si]", "retmode": "json", "retmax": 200}))
            ids = cache.read_json("pubmed", f"esearch_{nct}")["esearchresult"].get("idlist", [])
            registry = [r.get("pmid") for r in _references(cache, nct)]
            pmids = sorted({*ids, *[x for x in registry if x]}, key=int)
            if pmids and want("pubmed", f"esummary_{nct}", "json"):
                put("pubmed", f"esummary_{nct}", "json",
                    http.get(EUTILS_ESUMMARY, {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"}))
            # Abstracts of the papers that report the trial itself: a trial
            # publication type, or the registry's own results reference.
            reports = trial_reports(cache, nct)
            if reports and want("pubmed", f"efetch_{nct}", "xml"):
                put("pubmed", f"efetch_{nct}", "xml",
                    http.get(EUTILS_EFETCH, {"db": "pubmed", "id": ",".join(reports), "retmode": "xml"}))

    # Papers on the product in the indication that the registry and PubMed's
    # [si] links do not reach yet (a new paper is indexed with no DataBank
    # entry): by name, trial publication types only.
    for p in scope.products:
        key = product_search_key(p, scope)
        if want("pubmed", f"esearch_{key}", "json"):
            put("pubmed", f"esearch_{key}", "json",
                http.get(EUTILS_ESEARCH, {"db": "pubmed", "term": product_search_term(p, scope), "retmode": "json",
                                          "retmax": 100, "sort": "pub_date"}))
        ids = cache.read_json("pubmed", f"esearch_{key}")["esearchresult"].get("idlist", [])
        if ids and want("pubmed", f"efetch_{key}", "xml"):
            put("pubmed", f"efetch_{key}", "xml",
                http.get(EUTILS_EFETCH, {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}))
    return report


_TRIAL_PUBTYPES = ("Randomized Controlled Trial", "Clinical Trial", "Clinical Trial, Phase II",
                   "Clinical Trial, Phase III", "Clinical Trial, Phase IV", "Controlled Clinical Trial")


def trial_reports(cache: Cache, nct: str) -> list[str]:
    """PMIDs among a trial's publications that may report its results."""
    if not cache.has("pubmed", f"esummary_{nct}", "json"):
        return []
    summ = cache.read_json("pubmed", f"esummary_{nct}").get("result", {})
    results = {r.get("pmid") for r in _references(cache, nct) if r.get("type") == "RESULT"}
    out = []
    for pmid in summ.get("uids", []):
        rec = summ.get(pmid, {})
        if pmid in results or any(t in _TRIAL_PUBTYPES for t in rec.get("pubtype", []) or []):
            out.append(pmid)
    return out


def product_search_key(p: ProductScope, scope: Scope) -> str:
    return f"product_{p.inn}_{scope.indication_id}"


def product_search_term(p: ProductScope, scope: Scope) -> str:
    names = " OR ".join(f'"{n}"[tiab]' for n in (p.inn, *p.codes))
    indication = " OR ".join(f'"{t}"[tiab]' for t in scope.indication_terms)
    kinds = ("randomized controlled trial[pt] OR clinical trial, phase iii[pt] OR clinical trial, phase ii[pt] "
             "OR phase 3[ti] OR phase III[ti] OR randomised[ti] OR randomized[ti]")
    return f"({names}) AND ({indication}) AND ({kinds})"

def _references(cache: Cache, nct: str) -> list[dict]:
    doc = cache.read_json("ctgov", nct)
    return doc.get("protocolSection", {}).get("referencesModule", {}).get("references", []) or []

