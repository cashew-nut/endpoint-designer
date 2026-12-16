"""PubMed abstracts (efetch XML) and the per-arm results in them.

`parse_efetch` reads the XML into `Abstract`s. `read_values` is the rules
baseline: it finds the numbers an abstract reports for each arm ("138 [42%]
of 326 patients on 300 mg rocatinlimab", "1.34 events in the tozorakimab
group"), the trial each belongs to (the trial named last before it), and the
words that say what was measured (the clause before the numbers). Every value
keeps the sentence it came from, verbatim, as its quote.

A model can do the same reading (`publications.py`); either way, a value is
kept only if its quote is in the abstract word for word.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

NCT_RE = re.compile(r"\bNCT\d{8}\b")

# Publication types that report a trial's own results. Reviews, meta-analyses,
# comments and protocols are kept as publications, never read for numbers.
TRIAL_TYPES = ("Randomized Controlled Trial", "Clinical Trial", "Clinical Trial, Phase II",
               "Clinical Trial, Phase III", "Clinical Trial, Phase IV", "Controlled Clinical Trial")
# A paper about part of a trial's data: its numbers are for a subgroup or a
# pooled set, not the trial's arms as registered.
SECONDARY_RE = re.compile(r"\b(post[- ]?hoc|pooled|subgroup|sub-?analys[ie]s|secondary analys[ie]s|"
                          r"exploratory analys[ie]s|integrated analys[ie]s|analys[ie]s of|network meta|"
                          r"meta-analys[ie]s|"
                          r"long-term extension|open-label extension|plain language summary|"
                          r"rationale and design|design of)\b", re.I)


@dataclass
class Abstract:
    pmid: str
    title: str
    journal: str | None
    pub_date: str | None
    pub_types: list[str]
    nct_ids: list[str]            # DataBank list, then any named in the text
    sections: list[tuple[str | None, str]]  # (label, text), in order

    @property
    def text(self) -> str:
        return " ".join(t for _, t in self.sections)

    @property
    def reports_a_trial(self) -> bool:
        """A primary report of trial results: a trial publication type, and no
        sign in the title of a post hoc, pooled or extension analysis."""
        trial_type = any(t in TRIAL_TYPES for t in self.pub_types) or bool(
            re.search(r"\b(phase (?:3|III|2|II)|randomi[sz]ed)\b", self.title, re.I))  # indexing lags publication
        return trial_type and not SECONDARY_RE.search(self.title)

    def results_sections(self) -> list[tuple[str | None, str]]:
        """The sections that hold results (all of an unstructured abstract)."""
        labelled = [(lab, t) for lab, t in self.sections if lab]
        if not labelled:
            return self.sections
        return [(lab, t) for lab, t in labelled if re.match(r"(results?|findings|main results)\b", lab, re.I)]


def parse_efetch(xml: bytes | str) -> list[Abstract]:
    root = ET.fromstring(xml)
    out = []
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID") or ""
        title = _text(art.find(".//ArticleTitle"))
        journal = art.findtext(".//Journal/ISOAbbreviation") or art.findtext(".//Journal/Title")
        year = art.findtext(".//Journal/JournalIssue/PubDate/Year") or art.findtext(
            ".//Journal/JournalIssue/PubDate/MedlineDate")
        month = art.findtext(".//Journal/JournalIssue/PubDate/Month")
        pub_date = " ".join(x for x in (year, month) if x) or None
        types = [_text(t) for t in art.findall(".//PublicationTypeList/PublicationType")]
        sections = [(s.get("Label"), _text(s)) for s in art.findall(".//Abstract/AbstractText")]
        ncts = [_text(a) for a in art.findall(".//DataBankList/DataBank/AccessionNumberList/AccessionNumber")
                if NCT_RE.fullmatch(_text(a))]
        for n in NCT_RE.findall(" ".join(t for _, t in sections)):
            if n not in ncts:
                ncts.append(n)
        out.append(Abstract(pmid, title, journal, pub_date, types, ncts, [s for s in sections if s[1]]))
    return out


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


# ── the rules baseline ────────────────────────────────────────────────────

@dataclass
class AbstractValue:
    trial: str | None        # NCT id, when the abstract says which trial ("": a trial out of scope)
    measured: str            # the words that say what was measured, and when (numbers and arms taken out)
    arm: str                 # the arm, as the abstract names it
    value: str               # as printed, with "·" read as a decimal point
    value_num: float
    unit: str | None         # "%" | "events" | "points" | None
    n: int | None            # the arm's denominator, where printed ("of 326")
    count: int | None        # responders, where printed ("138 [42%]")
    quote: str               # the sentence, verbatim
    population: str | None = None  # "former smokers", where the sentence restricts it
    method: str = "rules"


# "138 [42%] of 326 patients", "63 (21%) participants", "85 patients (38%)"
_COUNT = (r"(?P<count>\d{1,5})(?:\s+(?:patients|participants))?\s*[\[(]\s*(?P<pct>\d{1,3}(?:[.·]\d+)?)\s*%\s*[\])]"
          r"(?:\s+of\s+(?P<den>\d{1,5}))?")
# "42.3%", "1.34 events", "−5.3 points"
_PLAIN = (r"(?<![\w.·/-])(?P<val>[-−–]?\d{1,4}(?:[.·]\d+)?)\s*(?P<unit>%|events?\b|exacerbations?\b|points?\b)")
_VALUE_RE = re.compile(f"{_COUNT}|{_PLAIN}")
_SENT_RE = re.compile(r"(?<=[a-z)\]][.])(?=[A-Z])|(?<=[.])\s+(?=[A-Z(])")
_STAT_WORDS_RE = re.compile(r"difference|ratio|reduction|relative|\bCI\b|\bHR\b|odds|p\s*[=<>]|interval", re.I)
_ARM_WORDS_RE = re.compile(r"\b(placebo|mg|dose|weekly|every|q\d{0,2}w|monthly|daily|vehicle)\b|-weekly\b", re.I)
_SAFETY_RE = re.compile(r"\badverse events?\b|\bserious\b|\bdeaths?\b|\bsafety\b|\bdiscontinu|\binfections?\b",
                        re.I)
_ARM_LEAD_RE = re.compile(r"^(?:of\s+)?(?:patients|participants|subjects|people)?\s*"
                          r"(?:who\s+(?:were\s+)?)?(?:on|in|with|receiving|received|given|treated with|for|"
                          r"assigned to)?\s*(?:the\s+)?", re.I)
_ARM_END_RE = re.compile(r"\s*(?:,|;|\)|\]|\(|\[|\band\b|\bvs\.?(?=\s)|\bversus\b|\bcompared\b|\bat week\b|\bhad\b|"
                         r"\bachieved\b|\breached\b|\bwere\b|\bwas\b|\brespectively\b|$)", re.I)
_POPULATION_RE = re.compile(r"\b(?:among|in)\s+(?:the\s+)?(former smokers|current smokers|"
                            r"overall population|primary population)", re.I)


# The primary estimand is the abstract's first; a later "treatment policy"
# analysis reports the same endpoint for the same arms, and must not be
# mistaken for it.
_ESTIMAND_RE = re.compile(r"treatment[- ]policy|non-?responder imputation", re.I)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s and s.strip()]


def read_values(ab: Abstract, trial_names: dict[str, str], arm_terms: tuple[str, ...]) -> list[AbstractValue]:
    """Every per-arm number in the abstract's results, by rules.

    `trial_names` maps each name the abstract might use (acronym, short name,
    NCT id) to the NCT id; `arm_terms` name the product (INN, codes)."""
    # Names are matched without regard to case: "Measure Up 2" is MEASURE UP 2.
    names = {k.lower(): v for k, v in trial_names.items()}
    # "ROCKET-IGNITE (IGNITE)": a short name the abstract defines.
    for m in re.finditer(r"([A-Z][\w-]{2,})\s*\(([A-Z][A-Za-z0-9-]{2,})\)", ab.text):
        if m.group(1).lower() in names and m.group(2).lower() not in names:
            names[m.group(2).lower()] = names[m.group(1).lower()]
    # "Measure Up 2" beside an in-scope "Measure Up 1": a trial this scope does
    # not hold. Its numbers must not fall to the trial named before it, so it
    # is a name too, of no trial ("").
    for name in list(names):
        m = re.fullmatch(r"(.*?[A-Za-z])[\s-]?(\d{1,2})", name)
        if m and m.group(1).lower() not in ("trial", "study", "part", "cohort", "phase", "week"):
            for other in re.finditer(rf"(?<![\w-]){re.escape(m.group(1))}[\s-]?(\d{{1,2}})(?![\w-])", ab.text,
                                     re.I):
                names.setdefault(other.group(0).lower(), "")
    linked = [n for n in ab.nct_ids if n in set(names.values())]
    default_trial = linked[0] if len(linked) == 1 else None
    name_re = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) +
                         r")(?![\w-])", re.I) if names else None
    out: list[AbstractValue] = []
    for _, section in ab.results_sections():
        estimand = None  # "In the treatment policy analysis, ..." holds until the section ends
        for sent in sentences(section):
            if m := _ESTIMAND_RE.search(sent):
                estimand = None if "non" in m.group(0).lower() else "treatment policy estimand"
            if not _SAFETY_RE.search(sent):
                for v in _sentence(sent, names, name_re, default_trial, arm_terms):
                    v.population = v.population or estimand
                    out.append(v)
    return out


def _clauses(sent: str) -> list[tuple[int, int]]:
    """Spans of the sentence's clauses: split at ";" and ", and" outside brackets."""
    spans, depth, start, i = [], 0, 0, 0
    while i < len(sent):
        ch = sent[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and (ch == ";" or sent.startswith(", and ", i)):
            spans.append((start, i))
            start = i + 1
        i += 1
    spans.append((start, len(sent)))
    return [(a, b) for a, b in spans if sent[a:b].strip()]


def _is_statistic(sent: str, m: re.Match) -> bool:
    """A difference, a ratio, a CI bound or a p-value, not an arm's result.

    Inside a bracket (or since the last ";" outside one), a plain number that
    comes after "difference", "ratio", "CI" and the like, with no arm count
    in between, is a statistic: "(...; percentage difference vs placebo: 300 mg
    rocatinlimab 29·5% [95% CI 22·3-36·1], p<0·001 and 150 mg 23·4% ...)"."""
    if m.group("count"):
        return False
    # The text at the number's own bracket depth, closed brackets left out.
    bufs: list[list[str]] = [[]]
    for ch in sent[:m.start()]:
        if ch in "([":
            bufs.append([])
        elif ch in ")]" and len(bufs) > 1:
            bufs.pop()
        else:
            bufs[-1].append(ch)
    seg = "".join(bufs[-1])
    if len(bufs) == 1:
        seg = seg.rsplit(";", 1)[-1]  # outside brackets, a ";" starts a new clause
    stat = None
    for stat in _STAT_WORDS_RE.finditer(seg):
        pass
    if stat is not None and not re.search(_COUNT, seg[stat.end():]):
        return True
    if re.search(r"\bby\s*$", sent[:m.start()]):
        return True  # "reduced exacerbation rates vs placebo by 29%": a relative reduction
    after = sent[m.end():m.end() + 30]
    if re.match(r"\s*(?:confidence|CI\b)", after) or re.match(r"\s*(?:[-–]|to)\s*-?\d", after):
        return True  # "95% confidence interval", or the lower end of a range
    return False


def _sentence(sent, names, name_re, default_trial, arm_terms) -> list[AbstractValue]:
    hits = [m for m in _VALUE_RE.finditer(sent) if not _is_statistic(sent, m)]
    if not hits:
        return []
    mentions = list(name_re.finditer(sent)) if name_re else []
    several = len({names[t.group(1).lower()] for t in mentions}) > 1
    first = hits[0].start()
    lead = _clean(sent[:first], [], names)
    out: list[AbstractValue] = []
    prev_arms: list[str] = []
    for a, b in _clauses(sent):
        mine = [m for m in hits if a <= m.start() < b]
        if not mine:
            continue
        clause = sent[a:b]
        in_clause = list(name_re.finditer(clause)) if name_re else []
        arms: list[str | None] = []
        for k, m in enumerate(mine):
            # Looking back, never past the number before: "36.6% in the 100-mg
            # abrocitinib group, 36.5% in the dupilumab group" has no arm of
            # this product for 36.5%.
            arm = _arm_after(sent[m.end():b], arm_terms) or _arm_before(
                sent[mine[k - 1].end() if k else a:m.start()], arm_terms)
            arms.append(arm)
        if "respectively" in clause and None in arms:
            arms = _respectively(sent, mine, b, arms, prev_arms, arm_terms)
        arms = _versus_pairs(sent, mine, arms, lead_text=sent[:first], arm_terms=arm_terms)
        arms = [_full_arm(x, arm_terms) if x else None for x in arms]
        prev_arms = [x for x in arms if x]
        measured = _clean(clause, [x for x in arms if x], names)
        if lead and a > first:  # a later clause: what the sentence opened with still applies
            measured = f"{lead} {measured}".strip()
        pop = _POPULATION_RE.search(sent[:mine[0].start()])
        population = pop.group(1).lower() if pop and pop.group(1).lower() in ("former smokers", "current smokers") \
            else None
        for m, arm in zip(mine, arms):
            if not arm:
                continue
            trial = default_trial
            if len({names[t.group(1).lower()] for t in in_clause}) == 1:
                trial = names[in_clause[0].group(1).lower()]
            elif several:
                trial = _trial_of(sent, m, mentions, names)
            elif mentions and mentions[0].start() < m.start():
                trial = names[mentions[0].group(1).lower()]
            if m.group("count"):
                value, unit, count = m.group("pct").replace("·", "."), "%", int(m.group("count"))
                n = int(m.group("den")) if m.group("den") else None
            else:
                value = m.group("val").replace("·", ".").replace("−", "-").replace("–", "-")
                u = m.group("unit").lower()
                unit = "%" if u == "%" else "events" if u.startswith(("event", "exacerbation")) else "points"
                count = n = None
            out.append(AbstractValue(trial, measured, arm, value, float(value), unit, n, count, sent, population))
    return out


def _trial_of(sent: str, m: re.Match, mentions: list[re.Match], names: dict[str, str]) -> str | None:
    """The trial a value belongs to, in a sentence that names more than one.

    A name that follows numbers ("7·1% in ECZTRA 1", "(...) in OBERON") claims
    the numbers since the name before it. Numbers after the last such name
    belong to a name that leads them ("and Measure Up 2 (166 [60%] ..."), and
    to no trial if none does ("... in ECZTRA 2 and EASI 75: 25·0% vs. 12·7%"
    could be either trial's)."""
    trailing = [t for t in mentions
                if re.search(r"(?:%|events?|points?|[)\]])\s*,?\s*(?:in|for)\s+(?:the\s+)?$", sent[:t.start()])]
    for t in trailing:
        if t.start() > m.end():
            return names[t.group(1).lower()]
    since = trailing[-1].end() if trailing else 0
    leading = [t for t in mentions if since <= t.start() < m.start()]
    return names[leading[-1].group(1).lower()] if leading else None


def _arm_after(rest: str, arm_terms) -> str | None:
    """" of 326 patients on 300 mg rocatinlimab; ..." -> "300 mg rocatinlimab"."""
    if re.match(r"\s*(?:,\s*)?(?:vs\.?|versus|compared|and\s+\d|and\s+\(?\d)", rest, re.I):
        return None  # the next words belong to the next number
    rest = re.sub(r"^\s*(?:events?|points?)\b", "", rest.lstrip())
    rest = _ARM_LEAD_RE.sub("", rest.strip())
    m = _ARM_END_RE.search(rest)
    arm = rest[:m.start()].strip() if m else rest.strip()
    arm = re.sub(r"\s+(?:groups?|arms?)$", "", arm).strip()
    return arm if arm and len(arm) <= 60 and _names_arm(arm, arm_terms) and " and " not in arm else None


def _arm_before(before: str, arm_terms) -> str | None:
    """"(rocatinlimab, 178 [33%] of 543 vs placebo, ..." -> "rocatinlimab"."""
    # "higher in the upadacitinib 15 mg (196 [70%] ...": the arm just before the bracket.
    before = re.sub(r"[(\[]\s*$", "", before.rstrip())
    tail = re.split(r"[;()\[\]]|\bvs\.?|\bversus\b|\band\b|\bcompared with\b|\bthan\b|\bin\b(?=\s+the\b)",
                    before)[-1]
    arm = re.sub(r"^(?:the|in|on|with|for)\s+", "", tail.strip(" ,:"), flags=re.I).strip()
    arm = re.sub(r"\s+(?:groups?|arms?)$", "", arm).strip()
    if _VERB_RE.search(arm) or re.search(r"/|\s(?:in|for)\s", arm):
        return None  # "placebo achieved an IGA score of 0 or 1:" names what was measured, not an arm
    return arm if arm and len(arm) <= 40 and _names_arm(arm, arm_terms) else None


_VERB_RE = re.compile(r"\b(?:achieved|achieving|had|has|have|was|were|reached|showed|maintained|improved|"
                      r"occurred|experienced|reported)\b", re.I)


def _respectively(sent, mine, end, arms, prev_arms, arm_terms):
    """"63 (21%) and 34 (23%) participants in the 4-weekly and 12-weekly
    amlitelimab groups, respectively": the arms are listed after the numbers,
    in their order. With no list ("1.37 and 2.07 events, respectively"), the
    previous clause's arms, in order."""
    out = list(arms)
    lead = (r"\s*(?:events?|points?)?\s*,?\s*(?:of\s+)?(?:patients|participants|subjects)?\s*"
            r"(?:in|on|receiving|with)?\s*(?:the\s+)?")
    listed_res = (re.compile(lead + r"(.+?)\s+(?:groups?|arms?)\b", re.I),
                  re.compile(lead + r"(.+?)\s*,?\s*respectively", re.I))
    for k in range(len(mine) - 1, -1, -1):
        rest = sent[mine[k].end():end]
        m = listed_res[0].match(rest) or listed_res[1].match(rest)
        if not m:
            continue
        listed = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1)) if x.strip()]
        first = k - len(listed) + 1
        if len(listed) > 1 and first >= 0 and all(_names_arm(x, arm_terms) for x in listed):
            for i, arm in zip(range(first, k + 1), listed):
                out[i] = arm
            break
    gap = [i for i, x in enumerate(out) if x is None]
    if gap and len(prev_arms) == len(gap):
        for i, arm in zip(gap, prev_arms):
            out[i] = arm
    return out


def _versus_pairs(sent, mine, arms, lead_text, arm_terms):
    """"more patients who received tralokinumab vs. placebo achieved ...:
    15·8% vs. 7·1%": two numbers joined by "vs." with no arm of their own take
    the two arms the sentence compared, in order."""
    pair = re.search(r"([\w-]+(?:\s+\d+(?:\.\d+)?\s*mg)?)\s+(?:vs\.?|versus|compared with)\s+(?:the\s+)?([\w-]+)",
                     lead_text, re.I)
    if not pair or not (_names_arm(pair.group(1), arm_terms) and _names_arm(pair.group(2), arm_terms)):
        return arms
    out = list(arms)
    for i in range(len(mine) - 1):
        if out[i] is None and out[i + 1] is None and re.fullmatch(
                r"\s*(?:vs\.?|versus)\s*", sent[mine[i].end():mine[i + 1].start()], re.I):
            out[i], out[i + 1] = pair.group(1), pair.group(2)
    return out


def _full_arm(arm: str, arm_terms) -> str:
    """"4-weekly" in "4-weekly and 12-weekly amlitelimab": the product's name
    goes with each."""
    low = arm.lower()
    if "placebo" in low or any(t.lower() in low for t in arm_terms) or not arm_terms:
        return arm
    return f"{arm} {arm_terms[0]}"


def _names_arm(text: str, arm_terms) -> bool:
    t = text.lower()
    return bool(_ARM_WORDS_RE.search(t)) or any(a.lower() in t for a in arm_terms)


def _clean(text: str, arms: list[str], names: dict[str, str]) -> str:
    """What was measured: the clause without its brackets, numbers, arms and
    trial names, so only the endpoint's own numbers (75 in EASI-75, 0 and 1
    in a vIGA-AD of 0 or 1, the week) are left."""
    t = _VALUE_RE.sub(" ", text)
    for _ in range(3):
        t = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", t)
    t = re.sub(r"[(\[][^)\]]*$", " ", t)  # a bracket left open at the end
    for a in sorted(arms, key=len, reverse=True):
        t = re.sub(rf"(?<![\w-]){re.escape(a)}(?![\w-])", " ", t, flags=re.I)
    t = re.sub(r"(?<![\w-])\d+[- ]weekly\b", " ", t)
    for n in sorted(names, key=len, reverse=True):
        t = re.sub(rf"(?<![\w-]){re.escape(n)}(?![\w-])", " ", t, flags=re.I)
    return " ".join(t.split()).strip(" ,;:.")
