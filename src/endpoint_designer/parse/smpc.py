"""Read the efficacy tables of an EU SmPC (the EMA "product information" PDF,
section 5.1) for one indication. Deterministic: no model is involved.

A PDF has no table markup, so a table is found by pdfplumber's ruling lines
and its header is rebuilt from where the words sit:

* the value columns are the cells of the first row with a label and a value;
* a header cell spanning several value columns is a group over them ("SOLO 1
  Week 16"); words in a cell over one column are that column's arm
  ("Dupilumab 300 mg Q2W");
* superscript footnote marks ("37.9 %g", "IGA 0 or 1c") are dropped by font
  size before any text is read;
* only the part of section 5.1 about the indication is read: from its heading
  ("Adults with atopic dermatitis") to the next indication that section 4.1
  lists, or 5.2.

The output is the same `TableValue` the FDA label parser gives, so the build
places SmPC numbers exactly as it places label numbers.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

from .label import TableValue, _statistic_row
from .pdf import page_texts

_CAPTION = re.compile(r"^\s*Table\s+(\d+)\s*[:.]?\s*(.*)$")
_VALUE = re.compile(r"^[-−–]?\d+(?:[.,]\d+)?\s*%?(?:\s*\(.*\))?$")


@dataclass
class SmpcTable:
    number: int
    caption: str
    page: int  # 1-based
    values: list[TableValue]
    # The table as text, header rows (one per header level, from each
    # column's header path) then body rows, for the oncology reader, which
    # reads statistic blocks rather than one value per cell.
    grid: tuple[tuple[str, ...], ...] = ()
    header_rows: int = 0


def _main_size(page) -> float:
    sizes = sorted(round(c["size"], 1) for c in page.chars)
    return sizes[len(sizes) // 2] if sizes else 10.0


def _no_superscripts(page):
    """The page without characters set clearly smaller than its body text."""
    cut = _main_size(page) * 0.8
    return page.filter(lambda o: o.get("object_type") != "char" or o.get("size", cut) >= cut)


def _lines(words: list[dict], tol: float = 3.0) -> list[list[dict]]:
    out: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if out and abs(out[-1][0]["top"] - w["top"]) <= tol:
            out[-1].append(w)
        else:
            out.append([w])
    return [sorted(line, key=lambda w: w["x0"]) for line in out]


# Words a PDF's kerning splits in two ("Plac ebo").
_SPLIT_WORDS = re.compile(r"\b(Plac) (ebo)\b|\b(D) (upilumab)\b")


def _clean(text: str | None) -> str:
    text = re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip().rstrip(" ,;:")
    text = _SPLIT_WORDS.sub(lambda m: "".join(g for g in m.groups() if g), text)
    text = re.sub(r"\b([QqEe])(\d) ?([Ww])\b", r"\1\2\3", text)  # "Q2 W" -> "Q2W"
    return re.sub(r"\s+([,;:])", r"\1", text)


def _caption_above(page, top: float) -> tuple[int, str] | None:
    """The "Table N: ..." caption nearest above a table, with the lines it
    wraps onto ("... in ADvocate-1, ADvocate-2 and" / "ADhere in adolescents")."""
    best = None
    for line in _lines(page.extract_words()):
        y = line[0]["top"]
        if y >= top or top - y > 80:
            continue
        text = " ".join(w["text"] for w in line)
        m = _CAPTION.match(text)
        if m:
            best = [int(m.group(1)), m.group(0)]
        elif best is not None:
            best[1] += " " + text
    return (best[0], _clean(best[1])) if best else None


def _text(words: list[dict]) -> str:
    return _clean(" ".join(" ".join(w["text"] for w in ln) for ln in _lines(words)))


def _header_paths(page, table, first_data: int, cols) -> dict[int, tuple[str, ...]]:
    """Each value column's header path, outermost first: ("SOLO 1 Week 16",
    "(FAS)", "Dupilumab 300 mg Q2W"). A header cell that spans several value
    columns is a group over all of them; words in a cell over one column are
    that column's arm. Words are placed by their centre, so a word the ruling
    cuts in two ("D|upilumab") is read whole."""
    data_top = table.rows[first_data].bbox[1]
    words = page.crop((table.bbox[0], table.bbox[1], table.bbox[2], data_top)).extract_words()
    groups: dict[int, list[str]] = {i: [] for i, _ in cols}
    arms: dict[int, dict[tuple, dict]] = {i: {} for i, _ in cols}

    def inside(w, c):
        x, y = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
        return c[0] <= x < c[2] and c[1] <= y < c[3]

    for row in table.rows[:first_data]:
        for cell in row.cells:
            if cell is None:
                continue
            over = [i for i, c in cols if min(cell[2], c[2]) - max(cell[0], c[0]) > 0.5 * (c[2] - c[0])]
            ws = [w for w in words if inside(w, cell)]
            if not over or not ws:
                continue
            if len(over) > 1:
                for i in over:
                    groups[i].append(_text(ws))
            else:
                arms[over[0]].update({(w["x0"], w["top"]): w for w in ws})
    return {i: tuple(dict.fromkeys(p for p in [*groups[i], _text(list(arms[i].values()))] if p)) for i, _ in cols}


_LEADING = re.compile(r"^\s*([-−–]?\d+(?:[.,]\d+)?)\s*(%?)")


def _leading_value(text: str) -> tuple[float | None, str | None]:
    """The number a cell leads with: "-11.4 (0.57)" -> -11.4; "51.2 % (44/86)" -> 51.2 %."""
    m = _LEADING.match(text)
    if not m:
        return None, None
    return float(m.group(1).replace(",", ".").replace("−", "-").replace("–", "-")), (m.group(2) or None)


def _grid(rows, first_data: int, cols, column_path) -> tuple[tuple[tuple[str, ...], ...], int]:
    """Header rows from the column paths (outermost level first, a path
    shorter than the deepest repeated downward), then the body as text."""
    depth = max((len(column_path[i]) for i, _ in cols), default=0)
    header = []
    for d in range(depth):
        header.append(("", *(column_path[i][min(d, len(column_path[i]) - 1)] if column_path[i] else ""
                             for i, _ in cols)))
    body = [(_clean(r[0]), *(_clean(r[i]) if i < len(r) and r[i] else "" for i, _ in cols)) for r in rows[first_data:]]
    return tuple(header) + tuple(body), depth


def table_grid(page, table) -> tuple[tuple[tuple[str, ...], ...], int]:
    rows = table.extract()
    first_data = next((i for i, r in enumerate(rows)
                       if _clean(r[0]) and any(_VALUE.match(re.sub(r"[*†‡]+$", "", _clean(c))) for c in r[1:] if c)), None)
    if not first_data:
        return (), 0
    cols = [(i, c) for i, c in enumerate(table.rows[first_data].cells) if c is not None and i > 0]
    return _grid(rows, first_data, cols, _header_paths(page, table, first_data, cols))


def _table_values(page, table, number: int, caption: str, page_no: int) -> list[TableValue]:
    rows = table.extract()
    # The first row with a label and a value. Header cells can hold stray
    # digits ("D 3" from a wrapped "300 mg"), but never a row label.
    first_data = next((i for i, r in enumerate(rows)
                       if _clean(r[0]) and any(_VALUE.match(re.sub(r"[*†‡]+$", "", _clean(c))) for c in r[1:] if c)), None)
    if first_data is None or first_data == 0:
        return []
    cols = [(i, c) for i, c in enumerate(table.rows[first_data].cells) if c is not None and i > 0]
    column_path = _header_paths(page, table, first_data, cols)
    out: list[TableValue] = []
    endpoint_label = None
    group = None
    for r in rows[first_data:]:
        label = _clean(r[0])
        # Significance marks set at body size ("11.4**", "43.1*") are not part of the value.
        cells = [(i, re.sub(r"(?<=\d)\s*[*†‡§¶#]+", "", _clean(r[i]))) for i, _ in cols if i < len(r) and r[i]]
        if not label and not cells:
            continue
        if label and not cells:  # a sub-heading row ("Adults", "Week 52")
            group = label
            continue
        statistic = _statistic_row(label) if label else None
        if group and re.match(r"^at weeks?\s+\d+$", label, re.I):
            label = f"{group}, {label[0].lower()}{label[1:]}"  # "PP NRS ≥ 4 improvement, at Week 4"
        if statistic is None and label:
            endpoint_label = label
        if endpoint_label is None:
            continue
        for i, text in cells:
            if not _VALUE.match(text.split(" (")[0].strip()) and statistic is None:
                continue
            num, unit = _leading_value(text)
            if unit is None and "%" in f"{label} {endpoint_label} {' '.join(column_path[i])}":
                unit = "%"  # "IGA 0 or 1, % responders" | "15.8"
            path = column_path[i]
            row_label = label if statistic is None else endpoint_label
            locator = f"SmPC p.{page_no} Table {number} · row '{row_label}' · column '{' / '.join(p for p in path if p)}'"
            out.append(TableValue(number, caption, "5.1", row_label, group, path, text,
                                  num, unit, locator, statistic))
    return out


def _page_lines(page) -> list[tuple[float, str, float]]:
    """(top, text, width) of each text line."""
    return [(ln[0]["top"], " ".join(w["text"] for w in ln), ln[-1]["x1"] - ln[0]["x0"])
            for ln in _lines(page.extract_words())]


def _is_heading(text: str, width: float, page_width: float) -> bool:
    """A short line that is not the end of a sentence: an indication or
    sub-heading ("Atopic dermatitis", "Clinical efficacy and safety in asthma")."""
    return len(text) <= 70 and width < page_width * 0.6 and not text.rstrip().endswith((".", ",", ";", ":"))


# What can stand before an indication's name in a heading: "Clinical efficacy
# and safety in adults with prurigo nodularis", "Adults with atopic dermatitis".
_HEAD_PREFIX = re.compile(
    r"^(?:clinical efficacy(?: and safety)?(?: in| –| -)?\s*)?"
    r"(?:(?:adults?|adolescents?|children|patients|paediatric patients)"
    r"(?:\s+and\s+(?:adults|adolescents|children))?\s+with\s+)?", re.I)
_SEC = re.compile(r"^\s*(\d\.\d)\s+\S")


def _indications(lines) -> list[str]:
    """The indication headings of section 4.1 ("Rheumatoid arthritis", "Asthma").
    `lines` is every (page, top, text, width, page_width) of the document."""
    out, inside = [], False
    for _, _, text, width, pw in lines:
        m = _SEC.match(text)
        if m:
            if inside:
                break
            inside = m.group(1) == "4.1"
            continue
        if inside and _is_heading(text, width, pw) and text[:1].isupper():
            out.append(re.sub(r"\s*\(.*?\)\s*", " ", text).strip().lower())  # drop "(PN)"
    return out


def _efficacy_spans(lines, terms: tuple[str, ...]) -> list[tuple[tuple[int, float], tuple[int, float]]]:
    """((page, top) start, (page, top) end) of each part of 5.1's clinical
    efficacy that is about `terms`. Only the document's first 5.1: a PDF that
    carries two SmPCs (tablets, oral solution) repeats it."""
    terms_l = tuple(t.lower() for t in terms)
    others = [i for i in _indications(lines) if not any(t in i for t in terms_l)]
    spans, start, in51, efficacy = [], None, False, False
    names_any = bool(others)
    end_pos = None
    for page_no, top, text, width, pw in lines:
        m = _SEC.match(text)
        if m and m.group(1) == "5.1":
            in51 = True
            continue
        if not in51:
            continue
        if m and m.group(1) == "5.2":
            end_pos = (page_no, top)
            break
        low = text.strip().lower()
        if not efficacy:
            efficacy = low.startswith("clinical efficacy")
            if efficacy and not names_any:
                start = (page_no, top)  # one indication: the whole efficacy part
            if not (efficacy and any(t in low for t in terms_l)):
                continue
        if not _is_heading(text, width, pw):
            continue
        head = _HEAD_PREFIX.sub("", low)
        if any(head.startswith(t) for t in terms_l):
            if start is None:
                start = (page_no, top)
        elif start is not None and names_any and any(head.startswith(o) for o in others):
            spans.append((start, (page_no, top)))
            start = None
    if start is not None:
        spans.append((start, end_pos or (10**6, 0.0)))
    return spans


def _pages_to_read(pdf_bytes: bytes) -> list[int]:
    """Section 4.1 and section 5.1's pages (1-based), found from a fast
    text pass, so only they get the slow layout analysis. A PDF that carries
    two SmPCs (tablets, oral solution) gives the first of each."""
    texts = list(page_texts(pdf_bytes))

    def first(pattern: str, after: int = 0) -> int | None:
        return next((i + 1 for i in range(after, len(texts)) if re.search(pattern, texts[i], re.M | re.I)), None)

    pages: set[int] = set()
    for start_pat, end_pat in ((r"^\s*4\.1\s+Therapeutic indications", r"^\s*4\.2\s"),
                               (r"^\s*5\.1\s+Pharmacodynamic", r"^\s*5\.2\s")):
        start = first(start_pat)
        if start is None:
            continue
        end = first(end_pat, start - 1) or len(texts)
        pages.update(range(start, end + 1))
    return sorted(pages) or list(range(1, len(texts) + 1))


def indication_sentences(pdf_bytes: bytes, terms: tuple[str, ...]) -> list[tuple[int, str]]:
    """(page, sentence) of section 4.1 that names the indication: the
    authorised indication as the current product information states it. The
    EMA medicines report's indication column can lag a new indication by
    months (Nucala's COPD, added after the CHMP opinion of 11 December 2025)."""
    out: list[tuple[int, str]] = []
    inside = False
    for page_no, text in enumerate(page_texts(pdf_bytes), start=1):
        if not inside:
            m = re.search(r"^\s*4\.1\s+Therapeutic indications", text, re.M | re.I)
            if not m:
                continue
            inside, text = True, text[m.end():]
        end = re.search(r"^\s*4\.2\s", text, re.M)
        body = re.sub(r"\s+", " ", text[: end.start()] if end else text)
        for sentence in re.split(r"(?<=\.)\s+(?=[A-Z])", body):
            if any(t.lower() in sentence.lower() for t in terms):
                out.append((page_no, sentence.strip()))
        if end:
            break
    return out


def parse_smpc(pdf_bytes: bytes, terms: tuple[str, ...]) -> list[SmpcTable]:
    """Efficacy tables of section 5.1 that sit in the part about `terms`
    (the whole of 5.1's efficacy part when the SmPC has one indication)."""
    return parse_smpc_indications(pdf_bytes, [terms])[0]


def parse_smpc_indications(pdf_bytes: bytes, terms_list: list[tuple[str, ...]]) -> list[list[SmpcTable]]:
    """`parse_smpc` for several indications of one SmPC (Dupixent's atopic
    dermatitis and COPD), laying out each page only once: the layout is most
    of the time."""
    import pdfplumber

    out: list[list[SmpcTable]] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        pages = {n: _no_superscripts(pdf.pages[n - 1]) for n in _pages_to_read(pdf_bytes)}
        lines = [(n, top, text, width, pg.width)
                 for n, pg in sorted(pages.items()) for top, text, width in _page_lines(pg)]
        found: dict[int, list] = {}  # page -> its ruled tables
        for terms in terms_list:
            tables: list[SmpcTable] = []
            spans = _efficacy_spans(lines, terms)
            wanted = {n for (a, _), (b, _) in spans for n in range(a, b + 1)} & set(pages)
            for n in sorted(wanted):
                page = pages[n]
                if n not in found:
                    found[n] = page.find_tables()
                for t in found[n]:
                    if not any((a, ta) <= (n, t.bbox[1]) < (b, tb) for (a, ta), (b, tb) in spans):
                        continue
                    cap = _caption_above(page, t.bbox[1])
                    if cap is None:
                        continue
                    number, caption = cap
                    values = _table_values(page, t, number, caption, n)
                    if values:
                        grid, header_rows = table_grid(page, t)
                        tables.append(SmpcTable(number, caption, n, values, grid, header_rows))
            out.append(tables)
    return out


# ── which trial and arm a column reports on ───────────────────────────────

def _name_re(name: str) -> re.Pattern | None:
    """"BREEZE-AD1" also matches "BREEZE- AD1" and "breeze ad1", as a whole
    token run ("SOLO 1" is not in "SOLO 12")."""
    parts = re.findall(r"[A-Za-z]+|\d+", name)
    if sum(len(p) for p in parts) < 4:
        return None
    return re.compile(r"(?<![A-Za-z0-9])" + r"[\s\-_]*".join(map(re.escape, parts)) + r"(?![A-Za-z0-9])", re.I)


def trial_names(acronym: str | None, org_study_id: str | None, secondary_ids=(), extra=()) -> list[str]:
    """Every name an SmPC may use for a trial: its acronym and the acronym
    without the programme ("JADE Mono-1" -> "Mono-1"), the sponsor's study id
    and its short form ("R668-AD-1526" -> "AD-1526"), and named secondary ids
    ("COMPARE"; EudraCT numbers are skipped)."""
    out: list[str] = []
    for a in (acronym, *extra):
        if a:
            out.append(a)
            rest = a.split(None, 1)[1] if " " in a.strip() else ""
            if len(re.sub(r"[^A-Za-z0-9]", "", rest)) >= 4:
                out.append(rest)
    if org_study_id:
        out.append(org_study_id)
        m = re.match(r"^[A-Z0-9]+-([A-Z]+-\d+)$", org_study_id)
        if m:
            out.append(m.group(1))
    out += [s for s in secondary_ids if not re.match(r"^\d{4}-\d{6}-\d{2}", s) and re.search(r"[A-Za-z]{3}", s)]
    return list(dict.fromkeys(out))


def trial_for_path(path: tuple[str, ...], caption: str, names: dict[str, list[str]]) -> tuple[str | None, str | None]:
    """(NCT id, the header that named it): the innermost header naming exactly
    one trial ("ECZTRA 1" under a "Monotherapy ECZTRA 1 and 2" banner), else a
    caption naming exactly one."""
    pats = {nct: [p for p in map(_name_re, ns) if p] for nct, ns in names.items()}

    def hits(text: str) -> set[str]:
        return {nct for nct, ps in pats.items() if any(p.search(text) for p in ps)}

    for h in reversed(path):
        found = hits(h)
        if len(found) == 1:
            return found.pop(), h
    found = hits(caption)
    return (found.pop(), None) if len(found) == 1 else (None, None)


# Header parts that say where a column sits, not which arm it is.
_CONTEXT = re.compile(
    r"^\(?(?:FAS|ITT)\b|^Weeks?\b|^W\d+$|treatment regimen|monotherapy$|combination(?: therapy)?$|"
    r"responders|pooled|^study$|^N\s*=", re.I)
_SUBGROUP = re.compile(r"(?:[≥<>≤]\s*\d+\s*kg)\s*$|\((?!ITT)[^)]*population\)", re.I)
_N = re.compile(r"\(?\s*N\s*=\s*(\d+)\s*\)?", re.I)


def column_arm(path: tuple[str, ...], trial_header: str | None, names: list[str], inn: str
               ) -> tuple[str, str | None, int | None]:
    """(arm, subgroup, N) from a column's header path: the headers that name
    neither the trial nor a timepoint or analysis set, joined. "UPA 15 mg"
    reads as the INN; "PBO" as placebo."""
    pats = [p for p in map(_name_re, names) if p]
    n = None
    parts = []
    subgroups = []
    for h in path:
        if h == trial_header or any(p.search(h) for p in pats):
            continue
        if re.match(r"^(?:non-)?responders at week", h, re.I):
            subgroups.append(h)  # re-randomised maintenance populations
            continue
        m = _N.search(h)
        if m:
            n = int(m.group(1))
            h = _N.sub(" ", h).strip()
        if h and not _CONTEXT.search(h):
            parts.append(h)
    # "Rate of moderate or severe exacerbations" over "Mepolizumab 100 mg SC":
    # an endpoint's header above the arms is not part of the arm's name.
    first = next((i for i, h in enumerate(parts)
                  if re.search(rf"\b({re.escape(inn)}|placebo|PBO)\b", h, re.I)), 0)
    parts = parts[first:]
    arm = re.sub(r"\((?:ITT|FAS)\b[^)]*\)", " ", " ".join(parts))
    arm = re.sub(r"\bPBO\b", "Placebo", arm)
    arm = re.sub(r"\b([A-Z]{3,4})\b", lambda m: inn if inn.upper().startswith(m.group(1)) else m.group(1), arm)
    sub = _SUBGROUP.search(arm)
    if sub:
        subgroups.append(sub.group(0).strip(" ()"))
        arm = arm[: sub.start()].strip()
    subgroup = " ".join(subgroups) or None
    return re.sub(r"\s+", " ", arm).strip(), subgroup, n


def is_n_row(label: str) -> bool:
    return bool(re.match(r"^(number of|patients randomi|subjects randomi|n$)", label.strip(), re.I))


_DUE_RE = re.compile(
    r"\b(?:Q[1-4]\s*/?\s*\d{4}|(?:January|February|March|April|May|June|July|August|September|October|November|"
    r"December)\s+\d{4}|\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+\d{4}|\d{2}/\d{4})\b")


@dataclass(frozen=True)
class SpecificObligation:
    page: int          # 1-based
    description: str
    due: str           # as worded: "Primary analysis clinical study report (CSR) Q4 2027 Final analysis CSR Q4 2029"
    first_due: str     # the first date in it: "Q4 2027"


def specific_obligations(pdf_bytes: bytes) -> list[SpecificObligation]:
    """Annex II.E of a conditional marketing authorisation: each specific
    obligation's description and due date. The table of contents names the
    section too; the section itself is the one that says "the following
    measures". A description ends at its last full stop before a due date,
    and the due text runs on while dates follow without a new sentence."""
    out: list[SpecificObligation] = []
    pages = list(page_texts(pdf_bytes))
    for page_no, text in enumerate(pages, start=1):
        m = re.search(r"E\.\s+SPECIFIC OBLIGATION.*?the following measures:\s*(?:Description\s+Due date)?", text,
                      re.S | re.I)
        if not m:
            continue
        body = text[m.end():]
        if page_no < len(pages) and not re.search(r"ANNEX III", body):
            body += "\n" + pages[page_no].split("ANNEX III")[0]
        body = re.sub(r"\s+", " ", body.split("ANNEX III")[0]).strip()
        pos = 0
        while (d := _DUE_RE.search(body, pos)) is not None:
            cut = body.rfind(".", pos, d.start())
            if cut < 0:
                break
            end = d.end()
            while (nxt := _DUE_RE.search(body, end)) is not None and "." not in body[end:nxt.start()]:
                end = nxt.end()
            out.append(SpecificObligation(page_no, body[pos:cut + 1].strip(), body[cut + 1:end].strip(),
                                          re.sub(r"\s+", " ", d.group(0))))
            pos = end
        break
    return out
