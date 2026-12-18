"""Regenerate tests/fixtures/cache from a real cache (after `designer fetch`).

    uv run python tests/make_fixtures.py cache
    uv run python tests/make_fixtures.py cache --add nsclc   # one scope's files only, the rest kept as they are
    uv run python tests/make_fixtures.py cache --guidance    # the guidance PDFs only

Trims each payload to what the build reads, so the fixtures stay small while
remaining real responses.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

OUT = Path(__file__).parent / "fixtures" / "cache"

CTGOV_KEEP_RESULTS = ("outcomeMeasuresModule",)
CTGOV_KEEP_PROTOCOL = ("identificationModule", "statusModule", "sponsorCollaboratorsModule", "conditionsModule",
                       "designModule", "outcomesModule", "referencesModule", "armsInterventionsModule",
                       "eligibilityModule")
def _terms() -> tuple[str, ...]:
    from endpoint_designer.scope import ALL, SCOPES

    return tuple(t for name in ALL for t in SCOPES[name].indication_terms)


TERMS = _terms()  # every indication the default build covers


def _dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def trim_label(doc: dict) -> dict:
    """Keep only the sections of section 14 for the scopes' indications, and their tables."""
    from endpoint_designer.parse.label import parse_label
    from endpoint_designer.scope import ALL, SCOPES

    r = doc["results"][0]
    text = " ".join(r["clinical_studies"])
    parsed = parse_label(r)
    numbers = {s.number for name in ALL for s in SCOPES[name].label_sections(parsed)}
    secs = [s for s in parsed.sections if s.number in numbers]
    text = " ".join(text[s.start:s.end] for s in secs)
    refs = {int(n) for n in re.findall(r"\bTable\s+(\d+)", text)}
    tables = [t for t in r.get("clinical_studies_table", [])
              if (mm := re.search(r"<caption>Table\s+(\d+)", t)) and int(mm.group(1)) in refs]
    keep = {k: r[k] for k in ("set_id", "version", "effective_time") if k in r}
    keep["openfda"] = {"application_number": r["openfda"].get("application_number", []),
                       "brand_name": r["openfda"].get("brand_name")}
    keep["clinical_studies"] = [text]
    keep["clinical_studies_table"] = tables
    if "indications_and_usage" in r:  # section 1: says when an approval is an accelerated one
        keep["indications_and_usage"] = r["indications_and_usage"]
    return {"results": [keep]}


def trim_ctgov(doc: dict) -> dict:
    out = {"hasResults": doc.get("hasResults")}
    out["protocolSection"] = {k: v for k, v in doc["protocolSection"].items() if k in CTGOV_KEEP_PROTOCOL}
    elig = out["protocolSection"].get("eligibilityModule", {})
    out["protocolSection"]["eligibilityModule"] = {k: elig[k] for k in ("minimumAge", "maximumAge") if k in elig}
    for iv in out["protocolSection"].get("armsInterventionsModule", {}).get("interventions", []):
        iv.pop("description", None)
    for ag in out["protocolSection"].get("armsInterventionsModule", {}).get("armGroups", []):
        ag.pop("description", None)  # the label, type and interventions say what the arm is for
    if "resultsSection" in doc:
        out["resultsSection"] = {k: v for k, v in doc["resultsSection"].items() if k in CTGOV_KEEP_RESULTS}
        for m in out["resultsSection"].get("outcomeMeasuresModule", {}).get("outcomeMeasures", []):
            # Analyses carry the hazard ratios and differences of oncology trials.
            for a in m.get("analyses", []) or []:
                for k in ("groupDescription", "estimateComment", "otherAnalysisDescription", "testedNonInferiority"):
                    a.pop(k, None)
            m.pop("description", None)
            for grp in m.get("groups", []):
                grp.pop("description", None)
    return out


def trim_esummary(doc: dict) -> dict:
    res = doc.get("result", {})
    out = {"uids": res.get("uids", [])}
    for u in out["uids"]:
        rec = res.get(u, {})
        out[u] = {k: rec.get(k) for k in ("title", "source", "pubdate", "pubtype")}
    return {"result": out}


def trial_names(ctgov_dir: Path) -> dict[str, str]:
    """Every name an abstract could link a scope trial by: NCT ids, acronyms,
    the names scope.py curates."""
    from endpoint_designer.build import _name_variants
    from endpoint_designer.scope import ALL, SCOPES

    names: dict[str, str] = {}
    for f in ctgov_dir.glob("*.json"):
        ident = json.loads(f.read_text())["protocolSection"]["identificationModule"]
        names[f.stem] = f.stem
        for v in _name_variants(ident.get("acronym") or ""):
            names[v] = f.stem
    for name in ALL:
        for p in SCOPES[name].products:
            for n, nct in p.trial_names:
                for v in _name_variants(n):
                    names[v] = nct
    return names


def trim_efetch(body: bytes, names: dict[str, str]) -> bytes | None:
    """Only the articles the build links to a scope trial (an NCT id in the
    abstract, or a trial named in the title), and only the elements it reads."""
    import xml.etree.ElementTree as ET

    from endpoint_designer.parse.abstract import parse_efetch

    keep_pmids = set()
    for ab in parse_efetch(body):
        if set(ab.nct_ids) & set(names.values()) or any(
                re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", ab.title) for n in names):
            keep_pmids.add(ab.pmid)
    if not keep_pmids:
        return None
    root = ET.fromstring(body)
    out = ET.Element("PubmedArticleSet")
    for art in root.iter("PubmedArticle"):
        if (art.findtext(".//MedlineCitation/PMID") or "") not in keep_pmids:
            continue
        cit = art.find("MedlineCitation")
        article = cit.find("Article")
        for child in list(article):
            if child.tag not in ("Journal", "ArticleTitle", "Abstract", "PublicationTypeList", "DataBankList"):
                article.remove(child)
        journal = article.find("Journal")
        if journal is not None:
            for child in list(journal):
                if child.tag not in ("JournalIssue", "Title", "ISOAbbreviation"):
                    journal.remove(child)
        for child in list(cit):
            if child.tag not in ("PMID", "Article"):
                cit.remove(child)
        new = ET.SubElement(out, "PubmedArticle")
        new.append(cit)
    return ET.tostring(out, encoding="utf-8")


def ema_fixture(src: Path, dest: Path, names: set[str]) -> None:
    from openpyxl import Workbook, load_workbook

    ws_in = load_workbook(src, read_only=True).active
    wb = Workbook()
    ws = wb.active
    header_seen = False
    for row in ws_in.iter_rows(values_only=True):
        if not header_seen:
            ws.append(list(row))
            header_seen = "Name of medicine" in row
            continue
        if row and row[1] in names:
            ws.append(list(row))
    wb.save(dest)


def trim_smpc(body: bytes, terms: tuple[str, ...]) -> bytes:
    """Only the pages the parser reads: section 4.1 (the indication list), the
    5.1 heading page, and the pages of 5.1 about the indication, plus the page
    where 5.2 starts. Pages are copied whole, so tables stay real."""
    import io

    import pdfplumber
    import pypdfium2 as pdfium

    from endpoint_designer.parse import smpc
    from endpoint_designer.parse.pdf import page_texts

    read = smpc._pages_to_read(body)
    with pdfplumber.open(io.BytesIO(body)) as pdf:
        pages = {n: smpc._no_superscripts(pdf.pages[n - 1]) for n in read}
        lines = [(n, top, text, width, pg.width)
                 for n, pg in sorted(pages.items()) for top, text, width in smpc._page_lines(pg)]
    spans = smpc._efficacy_spans(lines, terms)
    keep = {n for (a, _), (b, _) in spans for n in range(a, b + 1)}
    marks = {n for n, _, text, _, _ in lines
             if smpc._SEC.match(text) or text.strip().lower().startswith("clinical efficacy")}
    in_41 = {n for n in read if n < min((m for m, _, t, _, _ in lines if t.strip().startswith("4.2")), default=0) + 1}
    keep |= marks | in_41
    keep &= set(read)
    # Annex II.E, a conditional marketing authorisation's specific obligations (O4).
    keep |= {n for n, text in enumerate(page_texts(body), start=1)
             if re.search(r"E\.\s+SPECIFIC OBLIGATION.*?the following measures", text, re.S | re.I)}
    src = pdfium.PdfDocument(body)
    out = pdfium.PdfDocument.new()
    out.import_pages(src, [n - 1 for n in sorted(keep)])
    buf = io.BytesIO()
    out.save(buf)
    return buf.getvalue()


def trim_report(body: bytes, oncology: bool = False) -> bytes:
    """An assessment report cut to the first page (its title) and the pages
    where the rules baseline finds a regulator's judgement on an endpoint
    (`oncology`: as it reads oncology documents)."""
    import io

    import pypdfium2 as pdfium

    from endpoint_designer.parse import regulator

    pages = {1} | {ps.page for ps in regulator.pdf_passages(body)
                   if regulator.is_regulator_judgement(ps.text, oncology)}
    src = pdfium.PdfDocument(body)
    out = pdfium.PdfDocument.new()
    out.import_pages(src, [n - 1 for n in sorted(pages)])
    buf = io.BytesIO()
    out.save(buf)
    return buf.getvalue()


def copy_guidance(src: Path) -> None:
    """The FDA and EMA guidance PDFs, whole: search reads all of their text."""
    from endpoint_designer.scope import ALL, SCOPES, guidance_for

    (OUT / "guidance").mkdir(parents=True, exist_ok=True)
    for gd in guidance_for([SCOPES[n] for n in ALL]):
        if (f := src / "guidance" / f"{gd.key}.pdf").exists():
            shutil.copy(f, OUT / "guidance" / f.name)


def main(src: Path) -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("openfda_label", "openfda_drugsfda", "ctgov", "pubmed", "ema", "ema_pi", "ema_report"):
        (OUT / sub).mkdir(parents=True)
    for f in (src / "openfda_label").glob("*.json"):
        (OUT / "openfda_label" / f.name).write_text(_dumps(trim_label(json.loads(f.read_text()))))
    for f in (src / "openfda_drugsfda").glob("*.json"):
        shutil.copy(f, OUT / "openfda_drugsfda" / f.name)
    for f in (src / "ctgov").glob("*.json"):
        (OUT / "ctgov" / f.name).write_text(_dumps(trim_ctgov(json.loads(f.read_text()))))
    for f in (src / "pubmed").glob("*.json"):
        doc = json.loads(f.read_text())
        doc = trim_esummary(doc) if f.name.startswith("esummary") else doc
        (OUT / "pubmed" / f.name).write_text(_dumps(doc))
    names = trial_names(src / "ctgov")
    for f in (src / "pubmed").glob("efetch_*.xml"):
        if (body := trim_efetch(f.read_bytes(), names)) is not None:
            (OUT / "pubmed" / f.name).write_bytes(body)
    from endpoint_designer.scope import ALL, SCOPES

    ema_fixture(src / "ema" / "medicines_report.xlsx", OUT / "ema" / "medicines_report.xlsx",
                {p.ema_name for name in ALL for p in SCOPES[name].products})
    for f in (src / "ema_pi").glob("*.pdf"):
        (OUT / "ema_pi" / f.name).write_bytes(trim_smpc(f.read_bytes(), TERMS))
    for f in (src / "ema_report").glob("*.pdf"):
        (OUT / "ema_report" / f.name).write_bytes(trim_report(f.read_bytes()))
    copy_guidance(src)


def add_scope(src: Path, name: str) -> None:
    """Add one scope's files to the existing fixtures, leaving every other
    fixture as it is (a fresh fetch of the others could move their numbers)."""
    from endpoint_designer.cache import Cache
    from endpoint_designer.scope import SCOPES
    from endpoint_designer.sources.fetch import (FDA_ONCOLOGY_PAGES, fda_applications, fda_meeting_key, label_key,
                                                 product_search_key, scope_trial_ids)

    sc = SCOPES[name]
    cache = Cache(src)
    for sub in ("openfda_label", "openfda_drugsfda", "ctgov", "pubmed", "ema", "ema_pi", "ema_report", "fda_web"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for p in sc.products:
        if p.fda_brand:
            f = src / "openfda_label" / f"{label_key(p)}.json"
            (OUT / "openfda_label" / f.name).write_text(_dumps(trim_label(json.loads(f.read_text()))))
        for app in fda_applications(cache, p):
            shutil.copy(src / "openfda_drugsfda" / f"{app}.json", OUT / "openfda_drugsfda" / f"{app}.json")
        if p.smpc and (f := src / "ema_pi" / f"{p.smpc_slug}.pdf").exists():
            (OUT / "ema_pi" / f.name).write_bytes(trim_smpc(f.read_bytes(), sc.indication_terms))
        for path in p.ema_reports:
            if (f := src / "ema_report" / f"{Path(path).stem}.pdf").exists():
                (OUT / "ema_report" / f.name).write_bytes(trim_report(f.read_bytes(), sc.oncology))
        for date, kind, _media in p.fda_meetings:
            if (f := src / "fda_odac" / f"{fda_meeting_key(p, date, kind)}.pdf").exists():
                (OUT / "fda_odac").mkdir(parents=True, exist_ok=True)
                (OUT / "fda_odac" / f.name).write_bytes(trim_report(f.read_bytes(), sc.oncology))
        key = product_search_key(p, sc)
        for f in (src / "pubmed").glob(f"*_{key}.*"):
            if f.suffix == ".json":
                (OUT / "pubmed" / f.name).write_text(_dumps(json.loads(f.read_text())))
    names = trial_names(src / "ctgov")
    for ncts in scope_trial_ids(cache, sc).values():
        for nct in ncts:
            f = src / "ctgov" / f"{nct}.json"
            (OUT / "ctgov" / f.name).write_text(_dumps(trim_ctgov(json.loads(f.read_text()))))
            for g in (src / "pubmed").glob(f"*_{nct}.json"):
                doc = json.loads(g.read_text())
                doc = trim_esummary(doc) if g.name.startswith("esummary") else doc
                (OUT / "pubmed" / g.name).write_text(_dumps(doc))
    for p in sc.products:
        for f in [*(src / "pubmed").glob(f"efetch_{product_search_key(p, sc)}.xml")]:
            if (body := trim_efetch(f.read_bytes(), names)) is not None:
                (OUT / "pubmed" / f.name).write_bytes(body)
    for ncts in scope_trial_ids(cache, sc).values():
        for nct in ncts:
            f = src / "pubmed" / f"efetch_{nct}.xml"
            if f.exists() and (body := trim_efetch(f.read_bytes(), names)) is not None:
                (OUT / "pubmed" / f.name).write_bytes(body)
    if sc.oncology:
        for key in FDA_ONCOLOGY_PAGES:
            shutil.copy(src / "fda_web" / f"{key}.html", OUT / "fda_web" / f"{key}.html")
    # The EMA medicines report: this scope's rows added to the fixture's.
    from openpyxl import load_workbook

    wb = load_workbook(OUT / "ema" / "medicines_report.xlsx")
    ws = wb.active
    have = {row[1] for row in ws.iter_rows(values_only=True)}
    wanted = {p.ema_name for p in sc.products} - have
    header_seen = False
    for row in load_workbook(src / "ema" / "medicines_report.xlsx", read_only=True).active.iter_rows(values_only=True):
        if not header_seen:
            header_seen = bool(row) and "Name of medicine" in row
            continue
        if row and row[1] in wanted:
            ws.append(list(row))
    wb.save(OUT / "ema" / "medicines_report.xlsx")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--guidance" in args:
        copy_guidance(Path(args[0] if args[0] != "--guidance" else "cache"))
    elif "--add" in args:
        i = args.index("--add")
        add_scope(Path(args[0] if i else "cache"), args[i + 1])
    else:
        main(Path(args[0] if args else "cache"))
