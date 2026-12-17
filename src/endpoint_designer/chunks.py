"""Whole documents cut into passages, so search sees all of their text.

The graph quotes only what a fact rests on: a label sentence that cites a
trial, a table cell, a registry value, a regulator paragraph that judged an
endpoint. That leaves most of the text unsearchable, above all the EMA
assessment reports (about 9,500 paragraphs, of which the comments use a few
dozen). This module cuts each cached document into passages of its own
text, verbatim, each with a locator that finds it again:

  regulator PDF  one paragraph of a page, as regulator.pdf_passages finds it
                 ("p.47 ¶3"), which is the unit regulator comments already
                 quote, so a comment's passage and the search passage are one;
                 a paragraph over MAX_WORDS is cut at sentence ends ("p.47 ¶3
                 · part 2")
  EU SmPC        the same, for the SmPC itself (Annex I); the labelling and
                 the package leaflet that follow it are left out
  FDA label      each prescribing-information section (indications, dosage,
                 warnings, adverse reactions, specific populations,
                 pharmacology, clinical studies) in windows of whole sentences
                 ("clinical_studies chars 1200-2310")
  abstract       the title and abstract, cut only when long
  registry       brief summary, detailed description, eligibility criteria
                 and each outcome measure's definition

Nothing here is a fact: these passages carry no edges. They are evidence that
search can find and `passage` can show.
"""
from __future__ import annotations

import re
from collections.abc import Iterator

from .parse import regulator

TARGET_WORDS = 180  # a window closes at the first sentence end past this
MAX_WORDS = 300     # a paragraph longer than this is cut into windows

# Sections of the US prescribing information worth searching. The `_table`
# fields are left out (their cells are passages already), and so are
# subsections that repeat their parent (pregnancy is inside
# use_in_specific_populations) and the patient-facing text.
LABEL_FIELDS = ("indications_and_usage", "dosage_and_administration", "contraindications",
                "warnings_and_cautions", "adverse_reactions", "use_in_specific_populations",
                "clinical_pharmacology", "clinical_studies")

_SENT_END = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[•–-])")


def windows(text: str, target: int = TARGET_WORDS, limit: int = MAX_WORDS) -> list[tuple[int, int]]:
    """Character spans of `text` that cover it in order, each ending at a
    sentence end once it holds `target` words. A run with no sentence end (a
    flattened table) is cut at `limit` words."""
    ends = [m.start() for m in _SENT_END.finditer(text)] + [len(text)]
    spans: list[tuple[int, int]] = []
    start = 0
    for end in ends:
        while len(text[start:end].split()) > limit:  # no sentence end in reach: cut on a word
            words = list(re.finditer(r"\S+", text[start:end]))
            cut = start + words[limit - 1].end()
            spans.append((start, cut))
            start = cut + (len(text[cut:]) - len(text[cut:].lstrip()))
        if len(text[start:end].split()) >= target or end == len(text):
            if text[start:end].strip():
                spans.append((start, end))
            start = end + (len(text[end:]) - len(text[end:].lstrip()))
    return spans


def _parts(text: str) -> list[str]:
    """A paragraph as itself, or in windows when it is long."""
    if len(text.split()) <= MAX_WORDS:
        return [text]
    return [text[a:b].strip() for a, b in windows(text)]


def pdf_chunks(pdf_bytes: bytes, *, stop: re.Pattern | None = None) -> Iterator[tuple[str, str]]:
    """(locator, text) for every paragraph of a PDF, up to the page where
    `stop` first matches (excluded)."""
    for ps in regulator.pdf_passages(pdf_bytes, stop=stop):
        parts = _parts(ps.text)
        for k, part in enumerate(parts, start=1):
            yield (ps.locator if len(parts) == 1 else f"{ps.locator} · part {k}"), part


# The SmPC is Annex I of the EU product information; Annex II (conditions),
# Annex III (labelling and the package leaflet) follow it in the same PDF.
SMPC_END = re.compile(r"^\s*ANNEX II\s*$", re.M)


def smpc_chunks(pdf_bytes: bytes) -> Iterator[tuple[str, str]]:
    return pdf_chunks(pdf_bytes, stop=SMPC_END)


def label_chunks(label: dict) -> Iterator[tuple[str, str]]:
    for field in LABEL_FIELDS:
        text = " ".join(label.get(field) or [])
        for a, b in windows(text):
            yield f"{field} chars {a}-{b}", text[a:b].strip()


def abstract_chunks(title: str, sections: list[tuple[str | None, str]]) -> Iterator[tuple[str, str]]:
    body = " ".join(f"{label.title()}: {t}" if label else t for label, t in sections)
    if not body:
        return
    text = f"{title} {body}".strip()
    parts = _parts(text)
    for k, part in enumerate(parts, start=1):
        yield ("abstract" if len(parts) == 1 else f"abstract · part {k}"), part


def registry_chunks(study: dict) -> Iterator[tuple[str, str]]:
    ps = study.get("protocolSection") or {}
    desc = ps.get("descriptionModule") or {}
    fields = [("protocolSection.descriptionModule.briefSummary", desc.get("briefSummary")),
              ("protocolSection.descriptionModule.detailedDescription", desc.get("detailedDescription")),
              ("protocolSection.eligibilityModule.eligibilityCriteria",
               (ps.get("eligibilityModule") or {}).get("eligibilityCriteria"))]
    for locator, raw in fields:
        text = re.sub(r"\s+", " ", raw or "").strip()
        for a, b in windows(text):
            yield f"{locator} chars {a}-{b}", text[a:b].strip()
    outcomes = ps.get("outcomesModule") or {}
    for kind in ("primaryOutcomes", "secondaryOutcomes", "otherOutcomes"):
        for i, o in enumerate(outcomes.get(kind) or []):
            if not o.get("description"):
                continue  # the measure's title alone is a passage already
            text = re.sub(r"\s+", " ", f"{o.get('measure', '')}: {o['description']} "
                                       f"[{o.get('timeFrame') or 'no time frame'}]").strip()
            locator = f"protocolSection.outcomesModule.{kind}[{i}].description"
            parts = _parts(text)
            for k, part in enumerate(parts, start=1):
                yield (locator if len(parts) == 1 else f"{locator} · part {k}"), part
