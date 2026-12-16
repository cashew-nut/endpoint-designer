"""Regulatory decisions: Drugs@FDA submissions and the EMA medicines report."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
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
            )
        )
    return out


def indication_passages(text: str, terms: tuple[str, ...]) -> list[str]:
    """Sentences of an indication text that mention the indication."""
    sentences = re.split(r"(?<=[.;])\s+(?=[A-Z])", text)
    return [s.strip() for s in sentences if any(t.lower() in s.lower() for t in terms)]
