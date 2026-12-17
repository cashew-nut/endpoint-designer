"""Regulatory decisions: Drugs@FDA submissions and the EMA medicines report."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from html.parser import HTMLParser
from io import BytesIO


@dataclass(frozen=True)
class FdaSubmission:
    application_number: str
    sponsor: str | None
    submission_type: str
    submission_number: str
    status: str | None
    class_description: str | None
    action_date: str | None  # ISO
    docs: tuple[tuple[str, str], ...]  # (type, url)


def _iso8(d: str | None) -> str | None:
    if d and re.fullmatch(r"\d{8}", d):
        return f"{d[:4]}-{d[4:6]}-{d[6:]}"
    return d


def fda_submissions(drugsfda: dict) -> list[FdaSubmission]:
    out = []
    for app in drugsfda.get("results", []):
        for s in app.get("submissions", []) or []:
            docs = tuple(
                (d.get("type", ""), d.get("url", "").replace("http://", "https://", 1))
                for d in (s.get("application_docs") or [])
            )
            out.append(
                FdaSubmission(
                    application_number=app["application_number"],
                    sponsor=app.get("sponsor_name"),
                    submission_type=s.get("submission_type", ""),
                    submission_number=str(s.get("submission_number", "")),
                    status=s.get("submission_status"),
                    class_description=s.get("submission_class_code_description"),
                    action_date=_iso8(s.get("submission_status_date")),
                    docs=docs,
                )
            )
    return out


@dataclass(frozen=True)
class EmaMedicine:
    name: str
    product_number: str
    status: str
    inn: str
    active_substance: str
    therapeutic_area_mesh: str | None
    atc: str | None
    indication: str
    holder: str | None
    authorisation_date: str | None  # ISO
    url: str | None
    row: int  # 1-based spreadsheet row
    withdrawal_date: str | None = None  # ISO; "Application withdrawn" rows
    # The report's "Conditional approval" column. It says what holds now, so a
    # conditional MA that has since become a standard one reads "No".
    conditional: bool = False


_EMA_COLUMNS = {
    "name": "Name of medicine",
    "product_number": "EMA product number",
    "status": "Medicine status",
    "inn": "International non-proprietary name (INN) / common name",
    "active_substance": "Active substance",
    "therapeutic_area_mesh": "Therapeutic area (MeSH)",
    "atc": "ATC code (human)",
    "indication": "Therapeutic indication",
    "holder": "Marketing authorisation developer / applicant / holder",
    "authorisation_date": "Marketing authorisation date",
    "withdrawal_date": "Withdrawal of application date",
    "url": "Medicine URL",
    "category": "Category",
    "conditional": "Conditional approval",
}


def _ema_date(v) -> str | None:
    if isinstance(v, (datetime, date)):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, str) and re.fullmatch(r"\d{2}/\d{2}/\d{4}", v.strip()):
        d, m, y = v.strip().split("/")
        return f"{y}-{m}-{d}"
    return None


def _clean(v) -> str:
    return re.sub(r"\s+", " ", str(v or "").replace("&nbsp;", " ")).strip()


def ema_medicines(xlsx: bytes, names: set[str] | None = None) -> list[EmaMedicine]:
    """Human medicines from the EMA medicines report, optionally only those
    whose name (case-insensitive) is in `names`."""
    from openpyxl import load_workbook

    wb = load_workbook(BytesIO(xlsx), read_only=True)
    ws = wb.active
    header: dict[str, int] | None = None
    wanted = {n.lower() for n in names} if names else None
    out = []
    for r_i, row in enumerate(ws.iter_rows(values_only=True), start=1):
        if header is None:
            cells = [(_clean(c)) for c in row]
            if "Name of medicine" in cells:
                header = {c: i for i, c in enumerate(cells) if c}
            continue
        def col(key):
            i = header.get(_EMA_COLUMNS[key])
            return row[i] if i is not None and i < len(row) else None
        if _clean(col("category")) != "Human":
            continue
        name = _clean(col("name"))
        if wanted is not None and name.lower() not in wanted:
            continue
        out.append(
            EmaMedicine(
                name=name,
                product_number=_clean(col("product_number")),
                status=_clean(col("status")),
                inn=_clean(col("inn")),
                active_substance=_clean(col("active_substance")),
                therapeutic_area_mesh=_clean(col("therapeutic_area_mesh")) or None,
                atc=_clean(col("atc")) or None,
                indication=_clean(col("indication")),
                holder=_clean(col("holder")) or None,
                authorisation_date=_ema_date(col("authorisation_date")),
                url=_clean(col("url")) or None,
                row=r_i,
                withdrawal_date=_ema_date(col("withdrawal_date")),
                conditional=_clean(col("conditional")).lower() == "yes",
            )
        )
    return out


def indication_passages(text: str, terms: tuple[str, ...]) -> list[str]:
    """Sentences of an indication text that mention the indication."""
    sentences = re.split(r"(?<=[.;])\s+(?=[A-Z])", text)
    return [s.strip() for s in sentences if any(t.lower() in s.lower() for t in terms)]


# ── FDA oncology lifecycle pages (www.fda.gov) ────────────────────────────
# The Oncology Center of Excellence keeps three lists of cancer accelerated
# approvals: ongoing (with the post-marketing requirement that verifies the
# benefit), verified (converted to traditional approval) and withdrawn. One
# table each, one row per accelerated approval.


@dataclass(frozen=True)
class AcceleratedApproval:
    page: str                 # ongoing | verified | withdrawn
    row: int                  # 1-based data row of the page's table
    drug: str                 # "Lumakras (sotorasib)"
    brand: str                # "Lumakras"
    indication: str
    aa_date: str | None       # ISO
    text: str                 # the row as one line, for the evidence passage
    requirements: tuple[tuple[str, str], ...] = ()  # ("4071-1", "Conduct a multicenter ...")
    projected_completion: str | None = None  # ISO
    traditional_date: str | None = None      # verified: the conversion
    withdrawal_date: str | None = None       # withdrawn


class _Tables(HTMLParser):
    """Every <table> on a page as rows of cell texts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag in ("br", "p") and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(_clean("".join(self._cell).replace("\xa0", " ")))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _us_date(v: str | None) -> str | None:
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", (v or "").strip())
    return f"{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}" if m else None


_PMR_RE = re.compile(r"(?:^|\s)(\d{3,5}-\d{1,2}):\s*")


def fda_accelerated_approvals(page_html: str, page: str) -> list[AcceleratedApproval]:
    """The rows of one of FDA's cancer accelerated approval lists. Columns are
    found by their headings, which differ a little between the three pages."""
    p = _Tables()
    p.feed(page_html)
    out: list[AcceleratedApproval] = []
    for table in p.tables:
        if not table:
            continue
        head = [h.lower() for h in table[0]]

        def col(*words, _head=head):
            return next((i for i, h in enumerate(_head) if all(w in h for w in words)), None)

        c_drug, c_ind = col("drug"), col("indication")
        c_aa = col("aa date") if col("aa date") is not None else col("accelerated approval date")
        if c_drug is None or c_ind is None or c_aa is None:
            continue
        c_pmr, c_done = col("requirement"), col("completion")
        c_trad, c_wd = col("traditional"), col("withdrawal")
        for r_i, cells in enumerate(table[1:], start=1):
            if len(cells) <= max(c_drug, c_ind, c_aa):
                continue
            get = lambda i, _c=cells: _c[i] if i is not None and i < len(_c) else None  # noqa: E731
            drug = get(c_drug)
            reqs: list[tuple[str, str]] = []
            pmr = get(c_pmr) or ""
            parts = _PMR_RE.split(pmr)
            for ref, desc in zip(parts[1::2], parts[2::2]):
                reqs.append((ref, desc.strip()))
            out.append(AcceleratedApproval(
                page=page, row=r_i, drug=drug, brand=re.split(r"\s*\(", drug)[0].strip(),
                indication=get(c_ind), aa_date=_us_date(get(c_aa)),
                text=" | ".join(c for c in cells if c),
                requirements=tuple(reqs), projected_completion=_us_date(get(c_done)),
                traditional_date=_us_date(get(c_trad)), withdrawal_date=_us_date(get(c_wd))))
    return out


@dataclass(frozen=True)
class SurrogateEndpoint:
    row: int
    disease: str
    population: str
    endpoint: str
    approval: str     # "Accelerated", "Traditional", "Accelerated/Traditional"
    text: str


def fda_surrogate_endpoints(page_html: str, terms: tuple[str, ...]) -> list[SurrogateEndpoint]:
    """Rows of FDA's table of surrogate endpoints that were the basis of an
    approval whose disease or population names one of `terms`. The approval
    column's footnote is dropped from `approval` and kept in `text`."""
    p = _Tables()
    p.feed(page_html)
    out: list[SurrogateEndpoint] = []
    n = 0
    for table in p.tables:
        if not table:
            continue
        head = [h.lower() for h in table[0]]
        idx = {k: next((i for i, h in enumerate(head) if w in h), None)
               for k, w in (("disease", "disease"), ("population", "population"), ("endpoint", "surrogate"),
                            ("approval", "approval"))}
        if None in idx.values():
            continue
        for cells in table[1:]:
            n += 1
            if len(cells) <= max(idx.values()):
                continue
            where = f"{cells[idx['disease']]} {cells[idx['population']]}".lower()
            if not any(t.lower() in where for t in terms):
                continue
            approval = re.split(r"\*", cells[idx["approval"]])[0].strip()
            out.append(SurrogateEndpoint(n, cells[idx["disease"]], cells[idx["population"]], cells[idx["endpoint"]],
                                         approval, " | ".join(c for c in cells if c)))
    return out


_AA_BASIS_RE = re.compile(r"approved under accelerated approval based on (?P<basis>[^.\[]+?)\s*(?:\[see [^\]]*\]\s*)?\.",
                          re.I)


def accelerated_basis(indications: str, terms: tuple[str, ...]) -> list[tuple[str, str]]:
    """(sentence, basis) for each "This indication is approved under
    accelerated approval based on ..." sentence of a label's section 1 whose
    indication, the text since the previous such sentence, names one of
    `terms`. Highlights and full text often both carry it: one per basis."""
    out: dict[str, str] = {}
    prev = 0
    for m in _AA_BASIS_RE.finditer(indications):
        before = indications[max(prev, m.start() - 700):m.start()].lower()
        prev = m.end()
        if not any(t.lower() in before for t in terms):
            continue
        start = indications.rfind("This indication", 0, m.start())
        sentence = indications[start if start >= 0 and m.start() - start < 40 else m.start():m.end()]
        out.setdefault(m["basis"].strip(), " ".join(sentence.split()))
    return [(s, b) for b, s in out.items()]
