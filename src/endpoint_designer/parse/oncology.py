"""Oncology results tables in FDA labels, read as statistic blocks.

An oncology efficacy table is a stack of endpoint blocks, each a heading row
("PFS", "Overall Survival", "Objective Response Rate") and the statistics
under it, one column per arm:

    PFS
    Number (%) of patients with event     73 (47%)            116 (77%)
    Median in months (95% CI)             10.3 (6.7, NR)      6.0 (4.2, 6.2)
    Hazard ratio (95% CI)                 0.50 (0.37, 0.68)              <- one cell spanning both arms
    p-Value (stratified log-rank)         <0.001

A cell spanning the arms, or a cell under one experimental arm when the
control's says "---", is a comparison between arms (an effect); the rest are
each arm's own values. Header rows above the arm name a population when they
differ ("TPS ≥1%" | "TPS ≥50%" in KEYNOTE-042). Footnotes say which analysis
a number is from ("the protocol-specified final OS analysis conducted at 169
events") and who assessed it ("per BICR"). Deterministic: no model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .label import Table

# What a row holds, by its label. Order matters: the first match wins.
_KINDS = (
    ("skip", re.compile(r"=|^(?:ci|ne|nr)\b", re.I)),  # a legend row: "CI=Confidence Interval, NE=Not Estimable"
    ("hazard_ratio", re.compile(r"hazard\s*ratio|\bHR\b", re.I)),
    ("p_value", re.compile(r"p[- ]?value|log-?rank|\bCMH\b", re.I)),
    ("difference", re.compile(r"difference", re.I)),
    ("median", re.compile(r"\bmedian\b", re.I)),
    ("events", re.compile(r"\bevents?\b|\bdeaths?\b|disease progression or death|progressive disease|"
                          r"recurrent disease|patients with event", re.I)),
    ("landmark", re.compile(r"(?:duration|dor)\s*(?:≥|>=)\s*\d+\s*months|≥\s*\d+\s*months|rate at", re.I)),
    ("count", re.compile(r"^number of (?:responders|patients with (?:response|pcr))", re.I)),
    ("ci", re.compile(r"^\(?\s*\d+(?:\.\d+)?\s*%\s*CI\s*\)?$", re.I)),
)
# An endpoint named in a heading or a row label.
_ENDPOINTS = (
    ("Overall survival", re.compile(r"\bOS\b|overall survival|\bdeaths?\b", re.I)),
    ("Progression-free survival", re.compile(r"\bPFS\b|progression[- ]free survival", re.I)),
    ("Event-free survival", re.compile(r"\bEFS\b|event[- ]free survival", re.I)),
    ("Disease-free survival", re.compile(r"\bDFS\b|disease[- ]free survival", re.I)),
    ("Duration of response", re.compile(r"duration of (?:cns |intracranial )?response|\bDoR\b|response duration",
                                        re.I)),
    ("Pathological complete response", re.compile(r"\bpCR\b|patholog\w* complete response", re.I)),
    ("Complete response rate", re.compile(r"^complete response", re.I)),
    ("Partial response rate", re.compile(r"^partial response", re.I)),
    ("Objective response rate", re.compile(r"\bORR\b|(?:overall|objective) response rate|tumou?r response", re.I)),
)
_INTRACRANIAL = re.compile(r"\bCNS\b|intracranial", re.I)
_BICR = re.compile(r"\bBICR\b|\bBIPR\b|\bIRC\b|blinded independent|independent (?:central )?review", re.I)
_INVESTIGATOR = re.compile(r"\binvestigator", re.I)
_N_RE = re.compile(r"\b[nN]\s*=\s*(\d+)")
_NOT_A_VALUE = {"", "-", "–", "—", "---", "--", "NA", "N/A"}
# "10.3 (6.7, NR)", "48% (43, 53)", "11.2 (1.1+, 18.0+)", "0.50 (0.37, 0.68); <0.001", "73 (47%)"
_EST = r"(NR|NE|[<>]?\d+(?:\.\d+)?)\s*(%?)(\+?)"
_PAIR_RE = re.compile(rf"^\s*{_EST}\s*\(\s*{_EST}\s*[,–-]\s*{_EST}\s*\)\s*(?:[;,]\s*(.+))?$")
_COUNT_PCT_RE = re.compile(r"^\s*(\d+)\s*\(\s*(\d+(?:\.\d+)?)\s*%?\s*\)\s*$")
_SINGLE_RE = re.compile(rf"^\s*{_EST}\s*$")
_CI_ONLY_RE = re.compile(rf"^\s*\(\s*{_EST}\s*[,–-]\s*{_EST}\s*\)\s*$")
_CI_LEVEL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*CI", re.I)
_BIOMARKER_RE = re.compile(r"(PD-L1\s*)?\b(TPS|CPS|TC|IC)\s*(≥|>=|≤|<=|<|>)\s*(\d+(?:\.\d+)?)\s*%", re.I)
# "PD-L1 < 1%", "PD-L1 ≥ 1% to 49%" (CheckMate 9LA's SmPC): PD-L1 with no
# score named; the range's upper end is a second criterion.
_PDL1_RE = re.compile(r"\bPD-L1\s*(?:expression\s*)?(≥|>=|≤|<=|<|>)\s*(\d+(?:\.\d+)?)\s*%"
                      r"(?:\s*(?:to|-|–)\s*(\d+(?:\.\d+)?)\s*%)?", re.I)
# Prose cut-points: "a PD-L1 TPS of 50% or greater", "TPS of at least 1%",
# "CPS less than 1".
_WORDED_CUT_RE = re.compile(r"\b(TPS|CPS)\s+(?:of\s+)?(?:(less than)\s+(\d+(?:\.\d+)?)\s*%?|"
                            r"(?:at least\s+)?(\d+(?:\.\d+)?)\s*%\s*(?:or (?:greater|higher|more|above))?)",
                            re.I)
_OPS = {"≥": ">=", "≤": "<=", ">=": ">=", "<=": "<=", "<": "<", ">": ">"}


@dataclass(frozen=True)
class Parsed:
    value: float | None
    text: str
    unit: str | None  # "%" or None
    lower: float | None = None
    upper: float | None = None
    bounds: str | None = None  # ci | range
    count: int | None = None
    censored: bool = False  # "14.5+": still responding at last assessment
    p_value: str | None = None  # "0.50 (0.37, 0.68); <0.001": the p-value in the same cell


@dataclass
class OncoValue:
    table_number: int | None
    caption: str
    endpoint: str | None  # the endpoint this row is about: "Progression-free survival"
    endpoint_text: str  # its heading as the label words it: "Progression-free Survival per BICR"
    row_label: str
    kind: str  # events | median | hazard_ratio | p_value | difference | proportion | landmark | count
    column: int
    arm: str | None  # the arm's header, None for a value spanning the arms
    arms: tuple[str, ...]  # the arms a spanning value compares, experimental first
    population: str | None  # a header group above the arm, or a caption subgroup; None for the whole trial
    n: int | None
    parsed: Parsed
    footnotes: tuple[str, ...]
    locator: str
    assessor: str | None = None  # bicr | investigator
    ci_level: float | None = None
    row_index: int = -1


@dataclass
class _Col:
    index: int
    arm: str
    group: str | None
    n: int | None


def parse_cell(text: str) -> Parsed | None:
    t = text.strip()
    if t in _NOT_A_VALUE:
        return None
    if m := _COUNT_PCT_RE.match(t):
        return Parsed(float(m.group(2)), t, "%", count=int(m.group(1)))
    if m := _PAIR_RE.match(t):
        est, unit, plus = m.group(1), m.group(2), m.group(3)
        lo, hi = m.group(4), m.group(7)
        censored = bool(m.group(6) or m.group(9) or plus)
        return Parsed(_num(est), t, unit or None, _num(lo), _num(hi), "range" if censored else "ci",
                      censored=censored, p_value=(m.group(10) or None) and m.group(10).strip())
    if m := _SINGLE_RE.match(t):
        return Parsed(_num(m.group(1)), t, m.group(2) or None, censored=bool(m.group(3)))
    if m := _CI_ONLY_RE.match(t):
        return Parsed(None, t, None, _num(m.group(1)), _num(m.group(4)), "ci")
    return Parsed(None, t, None)  # "NS", "Not significant": kept as text


def _num(s: str | None) -> float | None:
    if s is None or s in ("NR", "NE") or s[:1] in "<>":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def endpoint_of(text: str) -> str | None:
    for name, rx in _ENDPOINTS:
        if rx.search(text):
            return f"Intracranial {name[0].lower()}{name[1:]}" if _INTRACRANIAL.search(text) else name
    return None


def assessor_of(*texts: str) -> str | None:
    t = " ".join(x for x in texts if x)
    if _BICR.search(t):
        return "bicr"
    if _INVESTIGATOR.search(t):
        return "investigator"
    return None


def biomarker_criteria(text: str) -> list[dict]:
    """"TPS ≥50%" -> [{"biomarker": "PD-L1 TPS", "op": ">=", "value": 50.0, "unit": "%"}]"""
    out = [{"biomarker": f"PD-L1 {m.group(2).upper()}", "op": _OPS[m.group(3)], "value": float(m.group(4)),
            "unit": "%"} for m in _BIOMARKER_RE.finditer(text or "")]
    for m in _WORDED_CUT_RE.finditer(text or ""):
        op = "<" if m.group(2) else ">="
        value = float(m.group(3) or m.group(4))
        out.append({"biomarker": f"PD-L1 {m.group(1).upper()}", "op": op, "value": value, "unit": "%"})
    if not out:
        for m in _PDL1_RE.finditer(text or ""):
            out.append({"biomarker": "PD-L1", "op": _OPS[m.group(1)], "value": float(m.group(2)), "unit": "%"})
            if m.group(3):
                out.append({"biomarker": "PD-L1", "op": "<=", "value": float(m.group(3)), "unit": "%"})
    return out


_CAPTION_SUBGROUP_RE = re.compile(r"(?:subgroup of (?:patients )?with|for patients who|in patients with)\s+(.+?)"
                                  r"(?:\s+in\s+[A-Z][\w-]*\s*$|\s*\(|$)", re.I)


def caption_population(caption: str) -> str | None:
    m = _CAPTION_SUBGROUP_RE.search(caption or "")
    return m.group(1).strip(" ,.") if m else None


def kind_of(label: str) -> str | None:
    for kind, rx in _KINDS:
        if rx.search(label):
            return kind
    return None


def _expand(row) -> list[tuple[int, int, object]]:
    """(first column, span, cell) for each cell of a data row."""
    out, col = [], 0
    for c in row:
        out.append((col, c.colspan, c))
        col += c.colspan
    return out


def _header_rows(table: Table) -> int:
    """Header rows as the data shows them: a label may mark the whole table
    as header (PACIFIC), and a heading spanning the table ("Event-free
    Survival (EFS) per BICR" in CHECKMATE-816) opens the first endpoint
    block, so the header ends at the first such heading or value row."""
    from .label import grid

    g = grid(table.rows)
    for i in range(1, min(table.header_rows, len(g))):
        row = g[i]
        spanning = bool(row and row[0]) and len({t for t in row if t}) == 1
        valued = any((p := parse_cell(t)) is not None and (p.value is not None or p.count is not None)
                     and not _N_RE.search(t) for t in row[1:] if t)
        if spanning or valued:
            return i
    return table.header_rows


def _columns(table: Table, header_rows: int | None = None) -> list[_Col]:
    """The arm columns: the header text nearest the data that is not an
    "n=154" line names the arm; a header above it that differs names a
    population (a group of arms)."""
    from .label import grid

    g = grid(table.rows)
    heads = g[: table.header_rows if header_rows is None else header_rows]
    width = max((len(r) for r in g), default=0)
    cols = []
    for c in range(1, width):
        texts = [h[c] for h in heads if c < len(h) and h[c]]
        n = None
        names = []
        for t in texts:
            m = _N_RE.search(t)
            if m:
                n = int(m.group(1))
            stripped = _N_RE.sub("", t).strip(" ,()")
            if stripped and stripped.lower() not in ("endpoint", "endpoints"):
                names.append(stripped)
        names = list(dict.fromkeys(names))
        arm = names[-1] if names else f"column {c}"
        group = names[-2] if len(names) > 1 else None
        # "nivolumab + ipilimumab + chemotherapy PD-L1 < 1%": the cut is the
        # population, the rest the arm.
        cut = _PDL1_RE.search(arm) or _BIOMARKER_RE.search(arm)
        if cut and group is None:
            group = arm[cut.start():cut.end()].strip()
            arm = (arm[:cut.start()] + arm[cut.end():]).strip(" ,;()") or arm
        cols.append(_Col(c, arm, group, n))
    return cols


def table_values(table: Table, footnote_of: dict[str, str] | None = None) -> list[OncoValue]:
    """Every statistic in an oncology efficacy table, on its endpoint, arm or
    pair of arms, and population."""
    if not table.rows or table.header_rows == 0:
        return []
    header_rows = _header_rows(table)
    cols = {c.index: c for c in _columns(table, header_rows)}
    caption_pop = caption_population(table.caption)
    cap_assessor = assessor_of(table.caption)
    out: list[OncoValue] = []
    endpoint = endpoint_text = None
    block_notes: tuple[str, ...] = ()
    last: dict[int, OncoValue] = {}  # column -> last value, for a "(95% CI)" row under it
    for r_i, row in enumerate(table.rows[header_rows:], start=header_rows):
        cells = _expand(row)
        if not cells:
            continue
        label_cell = cells[0][2]
        label = label_cell.text.strip(" ,;:")
        values = [(start, span, c) for start, span, c in cells[1:] if c.text.strip()]
        n_only = values and all(_N_RE.fullmatch(c.text.strip()) for _, _, c in values)
        if n_only:  # "n=101 | n=103": the N for the rows below (KEYNOTE-407's ORR)
            for start, span, c in values:
                if start in cols:
                    cols[start].n = int(_N_RE.search(c.text).group(1))
            continue
        if not values or all(c.text.strip() == label_cell.text.strip() for _, _, c in values):
            if label and len(label) < 80 and "=" not in label:  # an endpoint heading row
                endpoint = endpoint_of(label) or label
                endpoint_text = label
                block_notes = tuple(label_cell.footnotes)
            continue
        kind = kind_of(label)
        if kind == "skip":
            continue
        row_endpoint = endpoint_of(label)
        if kind is None:
            kind = "proportion" if row_endpoint else "other"
        if kind == "ci":
            for start, span, c in values:
                prev = last.get(start)
                p = parse_cell(c.text)
                if prev is not None and p is not None and prev.parsed.lower is None:
                    prev.parsed = Parsed(prev.parsed.value, f"{prev.parsed.text} {c.text.strip()}",
                                         prev.parsed.unit, p.lower, p.upper, "ci", prev.parsed.count)
            continue
        ep = row_endpoint if (row_endpoint and (kind in ("proportion", "count", "landmark") or endpoint is None
                                                 or row_endpoint != endpoint and kind == "median")) else endpoint
        ep_text = label if ep == row_endpoint and ep != endpoint else (endpoint_text or label)
        ci_level = float(m.group(1)) if (m := _CI_LEVEL_RE.search(label)) else None
        arm_cols = [c for c in cols.values()]
        for start, span, c in values:
            parsed = parse_cell(c.text)
            if parsed is None:
                continue
            notes = (*block_notes, *label_cell.footnotes, *c.footnotes)
            covered = [cols[i] for i in range(start, start + span) if i in cols]
            col = covered[0] if covered else None
            if col is None:
                continue
            group = col.group
            spanning = len(covered) > 1
            if kind in ("hazard_ratio", "difference", "p_value") and not spanning:
                # One experimental arm's comparison with the control (KEYNOTE-010:
                # two doses against docetaxel, "---" under docetaxel).
                same_pop = [x for x in arm_cols if x.group == group]
                control = same_pop[-1] if same_pop else None
                if control is not None and control.index == col.index and any(
                        o.text.strip() == c.text.strip() for s2, _, o in values if s2 != start):
                    continue  # the same comparison repeated under the control (CHECKMATE-816)
                arms = (col.arm, control.arm) if control and control.index != col.index else (col.arm,)
                arm = None
            elif spanning:
                arms = tuple(x.arm for x in covered)
                arm = None
            else:
                arms = (col.arm,)
                arm = col.arm
            loc = (f"Table {table.number} · row '{label}'"
                   f"{' under ' + repr(endpoint_text) if endpoint_text and ep_text != label else ''}"
                   f" · column '{' / '.join(x for x in (group, col.arm) if x)}'"
                   f"{' (spanning ' + str(len(covered)) + ')' if spanning else ''}")
            v = OncoValue(table.number, table.caption, ep, ep_text, label, kind, start, arm, arms,
                          group or caption_pop, col.n, parsed, notes, loc,
                          assessor_of(endpoint_text or "", label, *notes) or cap_assessor, ci_level, r_i)
            out.append(v)
            last[start] = v
    return out


# ── analyses (data cuts) from footnotes ──────────────────────────────────

_EVENTS_RE = re.compile(r"(\d{2,5})\s+(?:events|deaths)", re.I)
_CUTOFF_RE = re.compile(r"data cut-?off(?: date)?(?: of| on| was| is|:)?\s+([A-Z][a-z]+ \d{1,2}, \d{4}|"
                        r"\d{1,2}[ -][A-Z][a-z]+[ -]\d{4}|\d{4}-\d{2}-\d{2})", re.I)
_FRACTION_RE = re.compile(r"(\d{2})%\s+(?:of the )?(?:planned|expected|target) (?:number of )?(?:events|deaths)", re.I)


@dataclass(frozen=True)
class AnalysisNote:
    kind: str  # interim | primary | final | updated | not_stated
    label: str
    events: int | None = None
    data_cutoff: str | None = None
    information_fraction: float | None = None


def analysis_of(notes: tuple[str, ...]) -> AnalysisNote:
    """Which data cut a value is from, as its footnotes (or a registry time
    frame) say; "not_stated" when they don't."""
    notes = tuple(n for n in notes if n)
    text = " ".join(notes)
    low = text.lower()
    cutoff = m.group(1) if (m := _CUTOFF_RE.search(text)) else None
    if "final" in low:
        kind = "final"
    elif "updated" in low or "exploratory" in low or "descriptive" in low:
        kind = "updated"
    elif "interim" in low:
        kind = "interim"
    elif "primary analysis" in low:
        kind = "primary"
    elif cutoff:
        return AnalysisNote("not_stated", f"data cutoff {cutoff}", data_cutoff=cutoff)
    else:
        return AnalysisNote("not_stated", "not stated")
    events = int(m.group(1)) if (m := _EVENTS_RE.search(text)) else None
    frac = float(m.group(1)) / 100 if (m := _FRACTION_RE.search(text)) else None
    # The footnote sentence that says it, as the source words it.
    word = "updated" if kind == "updated" else kind
    sentence = next((n for n in notes if word in n.lower()), notes[0])
    return AnalysisNote(kind, sentence[:200], events, cutoff, frac)


_ITT_RE = re.compile(r"\bITT\b|intent(?:ion)?[- ]to[- ]treat|all randomi[sz]ed|full analysis set|\bFAS\b", re.I)
_RESPONDERS_RE = re.compile(r"\bresponders?\b|with (?:a )?(?:confirmed )?(?:objective )?(?:response|CR or PR)", re.I)


def population_of(text: str | None) -> tuple[str, list[dict], bool | None]:
    """(label, biomarker criteria, is_itt) for what a caption, header or
    registry population description says. The label is canonical, so the
    label's "TPS ≥50%" and the registry's "participants with PD-L1 TPS
    ≥50%" are one population."""
    crit = biomarker_criteria(text or "")
    if crit:
        return " and ".join(f"{c['biomarker']} {c['op']}{c['value']:g}%" for c in crit), crit, False
    if not text or _ITT_RE.search(text):
        return "all randomised", [], True
    if _RESPONDERS_RE.search(text):
        return "responders", [], False
    first = re.split(r"(?<=[.;])\s", text.strip())[0]
    return first[:100].rstrip(" .;"), [], False


# ── hazard ratios in abstract sentences ──────────────────────────────────

_ABSTRACT_HR_RE = re.compile(
    r"\b(?:hazard ratio|HR)\b(?:\s+for\s+[^,;()]{1,60}?)?\s*[,:=]?\s*(?:was\s+|of\s+)?"
    r"(\d?\.\d+)\s*[;,(]?\s*(\d{2}(?:\.\d+)?)\s*%\s*(?:CI|confidence interval)\s*[,:]?\s*"
    r"(\d?\.\d+)\s*(?:to|-|–|,)\s*(\d?\.\d+)\s*\)?"
    r"(?:\s*[;,]\s*(?:two-sided\s+|one-sided\s+)?P\s*(?:value\s*)?([<=>≤]\s*0?\.\d+|=\s*0?\.\d+))?",
    re.I)


_SENTENCE_SUBGROUP_RE = re.compile(r"\b(?:among|in) (?:the )?(?:subgroup of )?(?:patients|participants) "
                                   r"(?:with|who|whose) ([^,;()]{3,80})", re.I)


@dataclass(frozen=True)
class AbstractEffect:
    endpoint: str  # "Progression-free survival"
    value_text: str  # as printed, "0.50 (0.37, 0.68)", so its rounding is the source's
    value: float
    lower: float
    upper: float
    ci_level: float
    p_value: str | None
    population: str | None  # a biomarker cut the sentence names
    sentence: str


def abstract_effects(sentence: str) -> list[AbstractEffect]:
    """Each hazard ratio a results sentence states ("median progression-free
    survival was 10.3 months versus 6.0 months (hazard ratio for disease
    progression or death, 0.50; 95% CI, 0.37 to 0.68; P<0.001)"), on the
    endpoint named last before it."""
    out = []
    for m in _ABSTRACT_HR_RE.finditer(sentence):
        # The endpoint named last before the hazard ratio; else one inside
        # it ("the hazard ratio for PFS was 0.32"). Not the other way round:
        # "hazard ratio for disease progression or death" names the PFS
        # event, not overall survival.
        best = None
        for text in (sentence[:m.start()], sentence[m.start():m.start(1)]):
            at = -1
            for name, rx in _ENDPOINTS:
                for e in rx.finditer(text):
                    if e.start() > at and name not in ("Complete response rate", "Partial response rate"):
                        best, at = name, e.start()
            if best:
                break
        if best is None:
            continue
        crit = biomarker_criteria(sentence)
        sub = _SENTENCE_SUBGROUP_RE.search(sentence)
        population = population_of(sentence)[0] if crit else (sub.group(1).strip() if sub else None)
        out.append(AbstractEffect(best, f"{m.group(1)} ({m.group(3)}, {m.group(4)})", float(m.group(1)),
                                  float(m.group(3)), float(m.group(4)), float(m.group(2)),
                                  m.group(5).replace(" ", "") if m.group(5) else None, population, sentence))
    return out
