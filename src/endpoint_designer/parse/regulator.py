"""Regulator prose: EMA assessment reports and FDA reviews, as passages.

A passage is a paragraph of a PDF page, found from the page text: a line
that ends a sentence and a next line that starts one close a paragraph, and
the running header ("Assessment report EMA/396759/2021 Page 9/184") is
dropped. Its locator is the page and the paragraph's number on the page.

The deterministic baseline (`rules`) lives here too: a passage is kept when
it names an endpoint and carries a regulator's judgement, and the judgement's
stance is read from its wording. A model does the same job better (see
comments.py); the baseline is what a build does with no model configured.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .pdf import page_texts

# Running headers and footers of EMA reports and FDA reviews.
_HEADER = re.compile(
    r"^(?:Assessment report\s+EMA/\S+\s+Page \d+/\d+|EMA/\S+\s+Page \d+/\d+|Page \d+ of \d+|"
    r"Reference ID: \d+|\d+\s*$)", re.I)
_TOC = re.compile(r"\.{6,}\s*\d+\s*$")

ENDPOINT_RE = re.compile(
    r"\b(v?IGA(?:-AD)?|EASI(?:[\s-]?\d{2})?|SCORAD|POEM|DLQI|(?:PP|WP|Peak Pruritus|Worst Pruritus)[\s-]?NRS|NRS|"
    r"pruritus|itch|co-?primary|primary (?:efficacy )?endpoints?|key secondary endpoints?|responder|"
    # COPD
    r"exacerbations?|FEV\s?[1₁]|SGRQ|St\.? George'?s|CAT|E-RS(?::\s?COPD)?|TDI|trough|AUC\s?0-\d+\s?h?)\b", re.I)

# Oncology endpoints (O5). Acronyms match their case only.
ONCOLOGY_ENDPOINT_RE = re.compile(
    r"\b((?-i:PFS|OS|ORR|DoR|DOR|EFS|DFS|pCR|MPR|BICR|RECIST)|progression[- ]free survival|overall survival|"
    r"(?:objective|overall) response rate|duration of response|event[- ]free survival|disease[- ]free survival|"
    r"pathological complete response|major pathological response|blinded independent central review|"
    r"co-?primary|primary (?:efficacy )?endpoints?|key secondary endpoints?)\b", re.I)

# An oncology regulator's doubt about an endpoint is often about whether it
# can be interpreted at all (ODAC, 5 October 2023: "cannot be reliably
# interpreted"). Read before the general stances, oncology only.
_ONC_VOICE = re.compile(
    r"\b(reliabl[ey]|unreliable|confounded|bias(?:ed)?|interpret(?:ed|able|ation)|the committee|voted?|"
    r"posits?|clarifies)\b", re.I)
_ONC_CONCERN = re.compile(
    r"\b(cannot be reliably|not (?:be )?reliabl[ey]|unreliable|confounded|(?:systemic|potential) bias|"
    r"cannot be (?:interpreted|ruled out)|not interpretable|voted? (?:\S+ )?no|not (?:be )?adequately|"
    r"not put in place|difficult to overcome|(?:is|remains) unclear)\b", re.I)

# Words that carry the regulator's own judgement, not the applicant's claim.
_JUDGEMENT = re.compile(
    r"\b(CHMP|CHMP's|the Committee|FDA|the Agency|the review team|this reviewer|the reviewer|"
    r"endorsed|acceptable|not acceptable|agreed|appropriate|adequate|inadequate|questionable|"
    r"concerns?|questioned|requested|recommend(?:ed|s)?|acknowledged|considered|clinically (?:meaningful|relevant)|"
    r"supportive|robust(?:ness)?|sensitivity analys[ie]s)\b", re.I)

_STANCE = (
    ("concern", re.compile(
        r"\b(concerns?|questionable|not (?:been )?(?:endorsed|agreed|supported)|not (?:adequately|sufficiently|fully|been) (?:validated|justified|"
        r"demonstrated|established)|inadequate(?! response)|not acceptable|limitations?|uncertain(?:ty)?|"
        r"not foreseen|cannot be (?:concluded|excluded)|is questioned|of limited)\b", re.I)),
    ("requested_change", re.compile(
        r"\b(requested|was asked|were asked|is asked|should (?:be|have)|recommend(?:ed|s)?|invited to|"
        r"to provide|to submit|to justify|to discuss)\b", re.I)),
    ("accepted", re.compile(
        r"\b(endorsed|acceptable|agreed|appropriate|adequate|supported|in line with|"
        r"clinically (?:meaningful|relevant)|robust|consistent|well[- ]established|validated)\b", re.I)),
)


@dataclass
class Passage:
    page: int  # 1-based
    number: int  # paragraph on the page, 1-based
    text: str

    @property
    def locator(self) -> str:
        return f"p.{self.page} ¶{self.number}"


def pdf_passages(pdf_bytes: bytes, min_chars: int = 120, stop: re.Pattern | None = None) -> list[Passage]:
    """Paragraphs of every page, or of the pages before the one where `stop`
    first matches."""
    out: list[Passage] = []
    for page, text in enumerate(page_texts(pdf_bytes), start=1):
        if stop is not None and stop.search(text):
            break
        out += [Passage(page, n, para) for n, para in enumerate(_paragraphs(text), start=1) if len(para) >= min_chars]
    return out


_LINE_NUMBER = re.compile(r"^(\d{1,4})(?:\s+|$)")


def _unnumbered(lines: list[str]) -> list[str]:
    """Lines without the line numbers of a numbered page (FDA guidances, EMA
    drafts number every line in the margin): stripped only when most lines
    start with a number and those numbers mostly count up, so a list or a
    table of numbers is left alone. A line that was only its number becomes
    blank, as it was on the page."""
    nums = [(i, int(m.group(1))) for i, ln in enumerate(lines) if ln and (m := _LINE_NUMBER.match(ln))]
    filled = sum(1 for ln in lines if ln)
    if filled < 8 or len(nums) < 0.6 * filled:
        return lines
    rising = sum(1 for (_, a), (_, b) in zip(nums, nums[1:]) if 0 < b - a <= 3)
    if rising < 0.7 * (len(nums) - 1):
        return lines
    out = list(lines)
    for i, _n in nums:
        out[i] = _LINE_NUMBER.sub("", lines[i], count=1).strip()
    return out


def _paragraphs(page_text: str) -> list[str]:
    lines = _unnumbered([ln.strip() for ln in page_text.replace("\r", "").split("\n")])
    paras: list[list[str]] = [[]]
    for ln in lines:
        if not ln:
            if paras[-1]:
                paras.append([])
            continue
        if _HEADER.match(ln) or _TOC.search(ln):
            continue
        prev = paras[-1][-1] if paras[-1] else ""
        # A sentence end followed by a capitalised or numbered line, or a
        # heading-like short line, starts a new paragraph.
        if prev and (re.search(r"[.:;]$", prev) and re.match(r"^(?:[A-Z(•\-–]|\d+\.\s)", ln)
                     or len(prev) < 60 and not re.search(r"[,(]$", prev)):
            paras.append([])
        paras[-1].append(ln)
    out = []
    for p in paras:
        text = " ".join(p)
        text = re.sub(r"(\w)[­￾-]\s+(\w)", r"\1\2", text)  # hyphenation across lines
        out.append(re.sub(r"\s+", " ", text).strip())
    return [t for t in out if t]


# The regulator speaking, for the rules baseline, which has no other way to
# tell the CHMP's view from the applicant's description.
_REGULATOR_VOICE = re.compile(
    r"\b(CHMP|the Committee|FDA|the Agency|the review team|this reviewer|the reviewer|endorsed|"
    r"(?:is|was|were|are|considered|not) acceptable|agreed|questioned|concerns?|requested|acknowledged|"
    r"recommend(?:ed|s)?)\b", re.I)


def _endpoints(oncology: bool) -> re.Pattern:
    return ONCOLOGY_ENDPOINT_RE if oncology else ENDPOINT_RE


def _voice(s: str, oncology: bool) -> bool:
    return bool(_REGULATOR_VOICE.search(s) or (oncology and _ONC_VOICE.search(s)))


def is_candidate(text: str, oncology: bool = False) -> bool:
    """Worth a model's look: an endpoint is named and something is judged."""
    return bool(_endpoints(oncology).search(text)) and bool(_JUDGEMENT.search(text) or
                                                            (oncology and _ONC_VOICE.search(text)))


def is_regulator_judgement(text: str, oncology: bool = False) -> bool:
    """The rules triage, stricter than `is_candidate`: an endpoint is named in
    the same sentence as the regulator's own voice."""
    ep = _endpoints(oncology)
    return any(ep.search(s) and _voice(s, oncology) for s in _sentences(text))


def _sentences(text: str) -> list[str]:
    """Sentences, without table captions ("Table 16 Results of ...")."""
    return [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z])", text)
            if s.strip() and not re.match(r"^(?:Table|Figure)\s+\d+", s.strip())]


def rules_stance(text: str, oncology: bool = False) -> str:
    if oncology and _ONC_CONCERN.search(text):
        return "concern"
    for stance, pattern in _STANCE:
        if pattern.search(text):
            return stance
    return "neutral"


def judgement_sentence(text: str, oncology: bool = False) -> str:
    """The sentence of a passage that carries the judgement about an endpoint,
    else the first one naming an endpoint: the rules baseline's quote."""
    sentences = _sentences(text) or [text]
    ep = _endpoints(oncology)
    for s in sentences:
        if ep.search(s) and _voice(s, oncology):
            return s.strip()
    for s in sentences:
        if ep.search(s) and _JUDGEMENT.search(s):
            return s.strip()
    for s in sentences:
        if ep.search(s):
            return s.strip()
    return sentences[0].strip()


def norm_quote(text: str) -> str:
    """Whitespace, dashes and quotes made uniform, for the verbatim check."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[‐-―−]", "-", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in(quote: str, passage: str) -> bool:
    q = norm_quote(quote)
    return len(q) >= 20 and q in norm_quote(passage)
