"""Oncology: where each trial sits in the tumour type (biomarker, line of
therapy, setting), for `precedent --biomarker / --line / --setting`.

A trial's facets come from, in order of trust:
  - the narrower indication of an approval it supports (SUPPORTED_BY) or of
    an accelerated approval whose requirement it is to meet (TO_BE_MET_BY);
  - knowledge base terms (biomarkers.yaml, treatment_settings.yaml) in its
    registered titles and conditions.

Values are knowledge base ids (kras_g12c, second_line, adjuvant), except the
settings an approval's facets name that the knowledge base has no term for
(metastatic, locally_advanced, stage_iii), which are kept as written.
"""
from __future__ import annotations

import re

FACETS = ("biomarker", "line", "setting")

# Facets.line (scope.py) -> knowledge base line of therapy.
_LINE = {"first": "first_line", "second_plus": "second_line"}
# A query for second line means "after first line": later lines count too.
_LINE_ALSO = {"second_line": ("later_line",)}


def _pattern(term: str) -> re.Pattern:
    """Whole-token match; a short acronym (5 characters or fewer, with a
    capital) must match its case, as the knowledge base matcher does."""
    flags = 0 if (len(term) <= 5 and any(c.isupper() for c in term)) else re.I
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", flags)


class Terms:
    """Knowledge base biomarker and treatment-setting terms, with their
    synonyms, read once from the database's vocab tables."""

    def __init__(self, con) -> None:
        self.parent = dict(con.execute("SELECT id, parent FROM vocab.biomarkers").fetchall())
        self.setting_kind = dict(con.execute("SELECT id, kind FROM vocab.treatment_settings").fetchall())
        pairs: dict[str, list[tuple[str, str]]] = {"biomarker": [], "treatment_setting": []}
        for dim, table in (("biomarker", "biomarkers"), ("treatment_setting", "treatment_settings")):
            for tid, label in con.execute(f"SELECT id, label FROM vocab.{table}").fetchall():
                pairs[dim].append((tid, label))
            pairs[dim] += con.execute(
                "SELECT term_id, synonym FROM vocab.synonyms WHERE dimension = ?", [dim]).fetchall()
        # Longest first, so "EGFR exon 19 deletion" is read before "EGFR".
        self.patterns = {dim: [(tid, _pattern(s)) for tid, s in sorted(set(ps), key=lambda x: -len(x[1])) if s]
                         for dim, ps in pairs.items()}

    def find(self, dim: str, text: str) -> list[str]:
        return list(dict.fromkeys(tid for tid, p in self.patterns[dim] if p.search(text)))

    def in_text(self, text: str) -> list[tuple[str, str]]:
        """(facet, value) for every term the text names."""
        out = [("biomarker", b) for b in self.find("biomarker", text)]
        for s in self.find("treatment_setting", text):
            out.append(("line" if self.setting_kind.get(s) == "line_of_therapy" else "setting", s))
        return out


def trial_facets(g, con, scope, trials: list[str]) -> None:
    """graph.trial_facet rows for the scope's trials."""
    from .build import hid

    terms = Terms(con)

    def add(nct, facet, value, method, pid):
        if value:
            g.add("trial_facet", f"{nct}\x1f{facet}\x1f{value}", trial_id=nct, facet=facet, value=value,
                  method=method, passage_id=pid)

    # The approvals: a narrower indication's facets reach the trials that
    # support it and the trials that are to verify it.
    narrower = {}
    for (st, sid, rel, dt, did), e in g.edges.items():
        if rel == "FOR_NARROWER_INDICATION":
            narrower.setdefault(sid, []).append((g.rows["indication"][did], e["passage_id"]))
    obligations = g.rows.get("obligation", {})
    for (st, sid, rel, dt, did), e in list(g.edges.items()):
        if rel == "SUPPORTED_BY" and did in trials:
            decisions = [sid]
        elif rel == "TO_BE_MET_BY" and did in trials and sid in obligations:
            decisions = [obligations[sid]["decision_id"]]
        else:
            continue
        for dec in decisions:
            for ind, pid in narrower.get(dec, []):
                for b in terms.find("biomarker", ind.get("biomarker") or ""):
                    add(did, "biomarker", b, "narrower_indication", pid)
                add(did, "line", _LINE.get(ind.get("line") or "", ind.get("line")), "narrower_indication", pid)
                setting = ind.get("setting")
                add(did, "setting", setting, "narrower_indication", pid)

    # The registry: titles and conditions.
    for nct in trials:
        doc = hid("doc", "ctgov", nct)
        if doc not in g.rows.get("document", {}):
            continue
        titles = " · ".join(g.titles.get(nct, ()))
        if titles:
            tpid = g.passage(doc, "structured", "protocolSection.identificationModule.titles", titles)
            for facet, value in terms.in_text(titles):
                add(nct, facet, value, "registry_title", tpid)
        cpid = hid("passage", doc, "protocolSection.conditionsModule.conditions")
        cond = g.rows.get("passage", {}).get(cpid, {}).get("text") or ""
        for facet, value in terms.in_text(cond):
            add(nct, facet, value, "registry_conditions", cpid)


def resolve(con, facet: str, text: str) -> list[str]:
    """The facet values a person's word stands for: "KRAS G12C" -> kras_g12c;
    "EGFR" or "EGFR mutation" -> egfr_mutation and every EGFR alteration under
    it; "second" or "2L" -> second_line and later_line; "metastatic" as is."""
    t = text.strip()
    low = t.lower().replace("-", " ")
    if facet == "biomarker":
        ids = [r[0] for r in con.execute("""
            SELECT id FROM vocab.biomarkers WHERE lower(id) = ? OR lower(label) = ? OR lower(gene) = ?
            UNION SELECT term_id FROM vocab.synonyms WHERE dimension = 'biomarker' AND lower(synonym) = ?""",
                                          [low.replace(" ", "_"), low, low, t.lower()]).fetchall()]
        if not ids:
            ids = [r[0] for r in con.execute(
                "SELECT id FROM vocab.biomarkers WHERE contains(lower(label), ?)", [t.lower()]).fetchall()]
        # Every alteration under the ones named.
        parent = dict(con.execute("SELECT id, parent FROM vocab.biomarkers").fetchall())
        out = set(ids)
        changed = True
        while changed:
            add = {c for c, p in parent.items() if p in out} - out
            changed = bool(add)
            out |= add
        return sorted(out)
    words = {"first": "first_line", "second": "second_line", "second plus": "second_line",
             "later": "later_line", "third": "later_line"}
    ids = [r[0] for r in con.execute("""
        SELECT id FROM vocab.treatment_settings WHERE lower(id) = ? OR lower(label) = ?
        UNION SELECT term_id FROM vocab.synonyms WHERE dimension = 'treatment_setting' AND lower(synonym) = ?""",
                                      [low.replace(" ", "_"), low, t.lower()]).fetchall()]
    if not ids and low in words:
        ids = [words[low]]
    if not ids:
        ids = [low.replace(" ", "_")]  # a setting the knowledge base has no term for: metastatic, stage_iii
    return sorted({v for i in ids for v in (i, *_LINE_ALSO.get(i, ()))})


def of_trials(con, trial_ids: list[str]) -> dict[str, dict[str, list[str]]]:
    """trial -> facet -> values, for showing."""
    out: dict[str, dict[str, list[str]]] = {}
    if not trial_ids:
        return out
    for nct, facet, value in con.execute("""
            SELECT trial_id, facet, value FROM graph.trial_facet WHERE trial_id IN (SELECT unnest(?))
            ORDER BY trial_id, facet, value""", [trial_ids]).fetchall():
        out.setdefault(nct, {}).setdefault(facet, []).append(value)
    return out

