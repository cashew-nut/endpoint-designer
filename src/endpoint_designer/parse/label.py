"""Read an FDA label (openFDA `drug/label` JSON) into sections, trial
citations and results tables. Deterministic: no model is involved.

openFDA flattens section 14 (Clinical Studies) into one prose string, with the
tables split out into `clinical_studies_table` as SPL HTML. Section headings
survive as "14.1 Atopic Dermatitis ...", trials are cited inline as
"SOLO 1 (NCT02277743)", "(AD-1526; NCT03054428)" or "BOREAS [NCT03930732]",
and each table is referred to from the prose ("presented in Table 18"), which
is how a table is placed in its section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace, field
from html.parser import HTMLParser

NCT_RE = r"NCT\d{8}"
SECTION_RE = re.compile(r"(?:^|\s)(14\.\d{1,2})\s+(?=[A-Z])")
# "SOLO 1 (NCT02277743)", "CHRONOS (NCT…)", "BOREAS [NCT…]": up to three
# capitalised or numeric tokens directly before the bracket.
_TOKEN = r"(?:[A-Z][A-Za-z0-9\-]*|\d+)"
CITE_BEFORE_RE = re.compile(rf"({_TOKEN}(?:\s+{_TOKEN}){{0,2}})\s*[\(\[]\s*({NCT_RE})\s*[\)\]]")
# "(AD-1526; NCT03054428)", "(Liberty-AD-HAFT; NCT04417894)"
CITE_INSIDE_RE = re.compile(rf"[\(\[]([^;()\[\]]{{2,60}});\s*({NCT_RE})\s*[\)\]]")
BARE_NCT_RE = re.compile(NCT_RE)
# Parallel lists: "(AD-1, AD-2, AD-3; NCT03569293, NCT03607422, and NCT03568318,
# respectively)" and "ADvocate 1, ADvocate 2 and ADhere (NCT04146363, NCT04178967,
# NCT04250337)". Paired by position when the counts match.
CITE_LIST_RE = re.compile(rf"[\(\[]([^()\[\]]*?{NCT_RE}[^()\[\]]*?{NCT_RE}[^()\[\]]*)[\)\]]")
_NAME = r"[A-Z][A-Za-z0-9\-]*(?:\s+\d+)?"
LIST_BEFORE_RE = re.compile(rf"({_NAME}(?:\s*,\s*(?:and\s+)?{_NAME}|\s+and\s+{_NAME})+)\s*$")
TABLE_REF_RE = re.compile(r"\bTable\s+(\d{1,3})\b")


@dataclass(frozen=True)
class Section:
    number: str  # "14.1"
    heading: str  # the first words after the number, e.g. "Atopic Dermatitis Adults with…"
    start: int
    end: int
    lead: str = ""  # the first 160 characters after the number, for matching longer headings

    def matches(self, terms: tuple[str, ...], window: int = 45) -> bool:
        # Near the start of the heading: "Atopic Dermatitis ...", "Moderate to
        # Severe Atopic Dermatitis ...". A whole-section-14 label (one
        # indication, no 14.x) carries its opening paragraph as the heading.
        # Oncology headings name the setting first ("Adjuvant Treatment of
        # Early-Stage EGFR Mutation-Positive Non-Small Cell Lung Cancer"), so
        # an oncology scope reads further in (Scope.heading_window).
        head = (self.lead or self.heading).lower()[: 2000 if self.number == "14" else window]
        return any(t.lower() in head for t in terms)


@dataclass(frozen=True)
class Citation:
    nct_id: str
    acronym: str | None
    section: str
    start: int  # offsets into the clinical_studies text
    end: int
    sentence: str
    sentence_start: int


@dataclass
class Cell:
    text: str
    colspan: int = 1
    rowspan: int = 1
    header: bool = False
    footnotes: list[str] = field(default_factory=list)


@dataclass
class Table:
    index: int  # position in clinical_studies_table
    number: int | None  # "Table 18" -> 18
    caption: str
    rows: list[list[Cell]]
    header_rows: int


@dataclass(frozen=True)
class TableValue:
    table_number: int | None
    caption: str
    section: str | None
    row_label: str
    row_group: str | None
    column_path: tuple[str, ...]  # header texts top to bottom, e.g. ("SOLO 1", "DUPIXENT 300 mg Q2W")
    value_text: str
    value_num: float | None
    unit: str | None  # "%" or None
    locator: str
    # None for the endpoint's own value; "difference" or "ci" for the
    # "Difference from Placebo (95% CI)" rows under it, whose row_label is
    # then the endpoint row they belong to.
    statistic: str | None = None
    row_index: int = -1  # the table row it came from


def sections(text: str) -> list[Section]:
    marks = [(m.group(1), m.start(1)) for m in SECTION_RE.finditer(text)]
    if not marks and text.strip():
        # A one-indication label: section 14 has no subsections.
        return [Section("14", text[:2000], 0, len(text), text[:2000])]
    out = []
    for i, (number, start) in enumerate(marks):
        end = marks[i + 1][1] if i + 1 < len(marks) else len(text)
        heading = text[start + len(number):start + len(number) + 80].strip()
        lead = text[start + len(number):min(end, start + len(number) + 160)].strip()
        out.append(Section(number, heading, start, end, lead))
    return out


def section_at(secs: list[Section], offset: int) -> Section | None:
    for s in secs:
        if s.start <= offset < s.end:
            return s
    return None


def _sentence(text: str, start: int, end: int) -> tuple[str, int]:
    left = text.rfind(". ", 0, start)
    left = 0 if left < 0 else left + 2
    right = text.find(". ", end)
    right = len(text) if right < 0 else right + 1
    return text[left:right].strip(), left


# An oncology trial code: KEYNOTE-024, CHECKMATE-9LA, CodeBreaK 200 is not one.
_TRIAL_CODE_RE = re.compile(r"^[A-Z][A-Z0-9]{2,}-[A-Z0-9]+$")


def _clean_acronym(raw: str) -> str:
    raw = re.sub(r"^(?:Study|Trial)\s+", "", raw.strip())
    raw = re.sub(r"\s+", " ", raw)
    # "Non-Squamous NSCLC CHECKMATE-057 (NCT…)": the words before a trial
    # code are the sentence, not the trial's name.
    words = raw.split(" ")
    if len(words) > 1 and _TRIAL_CODE_RE.match(words[-1]):
        return words[-1]
    return raw


def citations(text: str, secs: list[Section] | None = None) -> list[Citation]:
    secs = secs if secs is not None else sections(text)
    found: dict[int, tuple[str, str | None, int, int]] = {}
    for m in CITE_LIST_RE.finditer(text):
        inner = m.group(1)
        ncts = list(BARE_NCT_RE.finditer(inner))
        if ";" in inner.split(ncts[0].group(0))[0]:
            names_text = inner.split(";")[0]
        else:
            before = LIST_BEFORE_RE.search(text[max(0, m.start() - 120):m.start()])
            names_text = before.group(1) if before else ""
        names = [_clean_acronym(n) for n in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", names_text) if n.strip()]
        if len(names) == len(ncts):
            for name, n in zip(names, ncts):
                pos = m.start(1) + n.start()
                found[pos] = (n.group(0), name, m.start(), m.end())
    for rx in (CITE_INSIDE_RE, CITE_BEFORE_RE):
        for m in rx.finditer(text):
            pos = m.start(2)
            if pos not in found:
                found[pos] = (m.group(2), _clean_acronym(m.group(1)), m.start(), m.end())
    for m in BARE_NCT_RE.finditer(text):
        found.setdefault(m.start(), (m.group(0), None, m.start(), m.end()))
    out = []
    for pos in sorted(found):
        nct, acronym, start, end = found[pos]
        sec = section_at(secs, pos)
        sentence, s_start = _sentence(text, start, end)
        out.append(Citation(nct, acronym, sec.number if sec else "", start, end, sentence, s_start))
    return out


# ── tables ────────────────────────────────────────────────────────────────


_FOOTNOTE_MARK_RE = re.compile(r"^[a-z†‡§¶*#,\s]{1,6}$")


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.caption: list[str] = []
        self.rows: list[list[Cell]] = []
        self.header_rows = 0
        self._in_caption = False
        self._in_thead = False
        self._in_tfoot = False
        self._cell: Cell | None = None
        self._buf: list[str] = []
        self._foot_depth = 0
        self._foot_buf: list[str] = []
        self._sup_depth = 0
        self._sup_buf: list[str] = []
        self._row: list[Cell] | None = None
        self._notes: dict[str, str] = {}  # footnote ID -> its text, for a later <footnoteRef IDREF=…>
        self._foot_id: str | None = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        a = {k.lower(): v for k, v in attrs}
        if tag == "footnote":
            self._foot_depth += 1
            self._foot_buf = []
            self._foot_id = a.get("id")
        elif tag == "footnoteref":
            # The same footnote again (KEYNOTE-024's "interim analysis" note on both HR rows).
            note = self._notes.get(a.get("idref") or "")
            if note and self._cell is not None:
                self._cell.footnotes.append(note)
        elif tag == "sup":
            self._sup_depth += 1
            self._sup_buf = []
        elif tag == "caption":
            self._in_caption = True
        elif tag == "thead":
            self._in_thead = True
        elif tag == "tfoot":
            self._in_tfoot = True
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            def span(name):
                try:
                    return max(int(a.get(name) or 1), 1)
                except ValueError:
                    return 1
            self._cell = Cell("", colspan=span("colspan"), rowspan=span("rowspan"),
                              header=(tag == "th" or self._in_thead))
            self._buf = []
        elif tag == "br" and self._cell is not None:
            self._buf.append(" ")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "footnote":
            self._foot_depth = max(0, self._foot_depth - 1)
            note = re.sub(r"\s+", " ", "".join(self._foot_buf)).strip()
            if self._foot_id and note:
                self._notes[self._foot_id] = note
            if self._cell is not None and note:
                self._cell.footnotes.append(note)
        elif tag == "sup" and self._sup_depth:
            self._sup_depth -= 1
            sup = "".join(self._sup_buf)
            # "EASI-75<sup>a</sup>": a footnote marker, dropped. Anything else
            # in a superscript (an exponent) is kept.
            if not _FOOTNOTE_MARK_RE.match(sup.strip()):
                self.handle_data(sup)
        elif tag == "caption":
            self._in_caption = False
        elif tag == "thead":
            self._in_thead = False
        elif tag == "tfoot":
            self._in_tfoot = False
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._cell.text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row and not self._in_tfoot:  # a <tfoot> row is a footnote, not data
                self.rows.append(self._row)
                if self._in_thead or all(c.header for c in self._row):
                    self.header_rows = len(self.rows)
            self._row = None

    def handle_data(self, data):
        if self._sup_depth:
            self._sup_buf.append(data)
        elif self._foot_depth:
            self._foot_buf.append(data)
        elif self._in_caption:
            self.caption.append(data)
        elif self._cell is not None:
            self._buf.append(data)


def parse_table(html: str, index: int) -> Table:
    p = _TableParser()
    p.feed(html)
    caption = re.sub(r"\s+", " ", "".join(p.caption)).strip()
    m = re.match(r"Table\s+(\d+)", caption)
    header_rows = p.header_rows or _infer_header_rows(p.rows)
    return Table(index, int(m.group(1)) if m else None, caption, p.rows, header_rows)


_DATA_CELL_RE = re.compile(r"^[-−–]?\d+(?:\.\d+)?\s*%?(?:\s*\(.*\))?$")


def _infer_header_rows(rows: list[list[Cell]]) -> int:
    """Header rows of a table marked up with plain <td> throughout: the
    leading rows before the first one holding a value ("44%", "36% (26%,
    46%)", "154"). Arm headers such as "200 mg QD N=154" are not values."""
    g = grid(rows)
    for i, line in enumerate(g):
        if any(_DATA_CELL_RE.match(c.strip()) for c in line[1:]):
            return i
    return 0


def grid(rows: list[list[Cell]]) -> list[list[str]]:
    """The table as a rectangle of texts, with colspan and rowspan filled in."""
    carry: dict[int, tuple[int, str]] = {}  # column -> (rows still covered, text)
    out: list[list[str]] = []
    for row in rows:
        line: list[str] = []
        col = 0
        pending = list(row)
        while pending or any(c >= col for c in carry):
            if col in carry:
                left, text = carry[col]
                line.append(text)
                if left <= 1:
                    del carry[col]
                else:
                    carry[col] = (left - 1, text)
                col += 1
                continue
            if not pending:
                break
            c = pending.pop(0)
            for k in range(c.colspan):
                line.append(c.text)
                if c.rowspan > 1:
                    carry[col + k] = (c.rowspan - 1, c.text)
            col += c.colspan
        out.append(line)
    width = max((len(r) for r in out), default=0)
    return [r + [""] * (width - len(r)) for r in out]


_NUM_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(%?)\s*$")


def parse_value(text: str) -> tuple[float | None, str | None]:
    m = _NUM_RE.match(text)
    if not m:
        return None, None
    return float(m.group(1)), (m.group(2) or None)


def table_values(table: Table, section: str | None) -> list[TableValue]:
    """Every data cell, addressed by its row label and its column's header path."""
    if not table.rows or table.header_rows == 0:
        return []
    g = grid(table.rows)
    headers = g[: table.header_rows]
    out: list[TableValue] = []
    group: str | None = None
    endpoint_label: str | None = None
    for r_i, row in enumerate(table.rows[table.header_rows:], start=table.header_rows):
        cells = g[r_i]
        if len(row) == 1 and row[0].colspan > 1:  # a spanning sub-heading row ("Adults"), or a footnote row
            if row[0].text and len(row[0].text) < 60 and "=" not in row[0].text:
                group = row[0].text
            continue
        label = cells[0].rstrip(" ,;:")
        statistic = _statistic_row(label)
        if statistic is None:
            endpoint_label = label
        elif endpoint_label is None:
            continue
        for col in range(1, len(cells)):
            text = cells[col]
            if not text:
                continue
            path = tuple(dict.fromkeys(h[col] for h in headers if col < len(h) and h[col]))
            num, unit = parse_value(text)
            locator = f"Table {table.number} · row '{label}' · column '{' / '.join(path)}'"
            if statistic is not None and text.strip() in ("-", "–", "—", "NA", "N/A"):
                continue  # the placebo column of a difference row
            out.append(TableValue(table.number, table.caption, section,
                                  label if statistic is None else endpoint_label, group, path, text, num, unit,
                                  locator, statistic, r_i))
    return out


_ARM_COLUMN_RE = re.compile(r"^(treatment|treatment group|arm)\b", re.I)
_DIFF_COLUMN_RE = re.compile(r"\b(difference|ratio|vs\.?\s+placebo|RR)\b", re.I)
_SKIP_COLUMN_RE = re.compile(r"^\(?\s*95\s*%\s*ci\s*\)?$|reduction|p[- ]value", re.I)


def trial_rows(values: list[TableValue], trial_names: dict[str, str]) -> list[TableValue]:
    """Tables laid out one trial per row block instead of one per column.

    "Trial | Treatment (N) | Rate | Rate Ratio vs. Placebo" (Dupixent's COPD
    tables) and "Study | DALIRESP | Placebo | RR" (Daliresp's, rows "Trial 5",
    "Trial 6") name the trial in the row label, so `trial_for_column` finds
    none. Rewrite each value so its column path is (trial, arm) and its row
    label is the statistic's column header: the shape the column-per-trial
    tables already have. A table that names no trial in its rows comes back
    unchanged; a blank row label continues the trial above it.
    """
    keys = {_trial_key(name): name for name in trial_names}
    if not any(v.row_label and _trial_key(v.row_label) in keys for v in values):
        return values
    out: list[TableValue] = []
    trial = arm = None
    row = None
    for v in values:
        # Two arms of one trial share a row label ("BOREAS" spans both rows):
        # the row's place in the table keeps their cells apart.
        v = replace(v, locator=f"{v.locator} · table row {v.row_index}")
        if v.row_index != row:
            row, arm = v.row_index, None
            if v.row_label:
                trial = keys.get(_trial_key(v.row_label))
        if trial is None:
            continue
        head = v.column_path[0] if v.column_path else ""
        if _ARM_COLUMN_RE.match(head):
            arm = v.value_text  # "DUPIXENT 300 mg Q2W (N=468)": this row's arm
            continue
        if _SKIP_COLUMN_RE.search(head):
            continue
        if len(v.column_path) > 1:
            # "Exacerbations Per Patient-Year" over "DALIRESP" | "Placebo" | "Absolute Reduction".
            col_arm = v.column_path[-1]
            if _SKIP_COLUMN_RE.search(col_arm):
                continue
            if re.match(r"(effect|difference)\b", col_arm, re.I):
                if arm:  # "Effect": the difference from placebo, under the arm left of it
                    out.append(replace(v, row_label=head, column_path=(trial, arm), statistic="difference"))
                continue
            if "placebo" not in col_arm.lower():
                arm = col_arm
            out.append(replace(v, row_label=head, column_path=(trial, col_arm)))
        elif _DIFF_COLUMN_RE.search(head):
            if arm and "placebo" not in arm.lower():
                out.append(replace(v, row_label=head, column_path=(trial, arm), statistic="difference"))
        elif arm:
            out.append(replace(v, row_label=head, column_path=(trial, arm)))
    return out


def _statistic_row(label: str) -> str | None:
    """"Difference from Placebo (95% CI)" -> difference; "(95% CI)" -> ci."""
    low = label.lower().strip()
    if low.startswith("difference"):
        return "difference"
    if re.match(r"^\(?\s*95\s*%\s*ci\s*\)?$", low):
        return "ci"
    return None


def place_tables(text: str, secs: list[Section], tables: list[Table]) -> dict[int, str | None]:
    """Table number -> the section whose prose first refers to it."""
    first_ref: dict[int, int] = {}
    for m in TABLE_REF_RE.finditer(text):
        first_ref.setdefault(int(m.group(1)), m.start())
    out: dict[int, str | None] = {}
    for t in tables:
        if t.number is None:
            continue
        pos = first_ref.get(t.number)
        sec = section_at(secs, pos) if pos is not None else None
        out[t.number] = sec.number if sec else None
    return out


N_RE = re.compile(r"\(?\s*N\s*=\s*(\d+)\s*\)?", re.I)


def column_arm(path: tuple[str, ...], trial_header: str | None) -> tuple[str, str | None, int | None]:
    """Split a column's header path into (arm, subgroup, N).

    The first header that is neither the trial's name nor an "(N=82)" is the
    arm; any header below it ("<30 kg") is a subgroup of that arm. A trailing
    "N=82" on any header is the column's N."""
    n = None
    parts = []
    for h in path:
        if trial_header is not None and norm_key(h) == norm_key(trial_header):
            continue
        m = N_RE.search(h)
        if m:
            n = int(m.group(1))
            h = N_RE.sub("", h)
        h = h.strip(" ,")
        if h:
            parts.append(h)
    if not parts:
        return "", None, n
    return parts[0], (" ".join(parts[1:]) or None), n


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _trial_key(s: str) -> str:
    """"Trial AD-1" and "AD-1" are the same trial."""
    return norm_key(re.sub(r"^\s*(?:trial|study)s?[\s\-]*", "", s, flags=re.I))


@dataclass
class ParsedLabel:
    text: str
    sections: list[Section]
    citations: list[Citation]
    tables: list[Table]
    table_sections: dict[int, str | None]

    def sections_for(self, terms: tuple[str, ...], window: int = 45) -> list[Section]:
        return [s for s in self.sections if s.matches(terms, window)]


def parse_label(label: dict) -> ParsedLabel:
    text = " ".join(label.get("clinical_studies") or [])
    secs = sections(text)
    tables = [parse_table(h, i) for i, h in enumerate(label.get("clinical_studies_table") or [])]
    return ParsedLabel(text, secs, citations(text, secs), tables, place_tables(text, secs, tables))


def trial_for_column(
    path: tuple[str, ...], caption: str, acronyms: dict[str, str]
) -> tuple[str | None, str | None]:
    """(NCT id, the header that named it) for a table column: a header in its
    path naming a trial acronym cited in the same section, else the caption
    naming exactly one."""
    keys = {norm_key(a): nct for a, nct in acronyms.items() if a}
    keys.update({_trial_key(a): nct for a, nct in acronyms.items() if a and _trial_key(a) not in keys})
    for h in path:
        nct = keys.get(norm_key(h)) or keys.get(_trial_key(h))
        if nct:
            return nct, h
    cap = norm_key(caption)
    hits = {nct for k, nct in keys.items() if k and k in cap}
    # "SOLO 1" is inside "SOLO 1 and SOLO 2"; only a single trial named in
    # the caption is unambiguous.
    return (next(iter(hits)), None) if len(hits) == 1 else (None, None)
