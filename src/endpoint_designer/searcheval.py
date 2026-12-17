"""`designer eval search`: keyword, semantic and hybrid search side by side.

Each question in assets/search_questions.json says what a relevant passage
contains, in the documents' own words (patterns), and optionally which kind
of document and which product it must come from. The questions themselves
are worded as a scientist would ask them, often in other words, which is
where search by meaning should help and search by words should not.

For each mode it reports, over all questions:

* hit@1, hit@5: the share of questions with a relevant passage first, or in
  the top 5;
* MRR@10: the mean of 1/rank of the first relevant passage in the top 10
  (0 when there is none);
* P@10: the share of the top 10 that is relevant.

The patterns are a judgement (made by reading the pooled top 10 of every
mode), so treat small differences as noise.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources

from . import query

MODES = ("keyword", "semantic", "hybrid")


def questions() -> list[dict]:
    text = resources.files("endpoint_designer").joinpath("assets/search_questions.json").read_text()
    return json.loads(text)["questions"]


def relevant(q: dict, hit: query.Hit) -> bool:
    if q.get("source") and hit.group not in q["source"]:
        return False
    if q.get("product") and not set(q["product"]) & set(hit.products):
        return False
    return all(re.search(p, hit.text, re.I) for p in q.get("all", []))


@dataclass
class ModeScore:
    mode: str
    hit1: float = 0.0
    hit5: float = 0.0
    mrr10: float = 0.0
    p10: float = 0.0
    per_question: list[dict] = field(default_factory=list)


def run(con, qs: list[dict] | None = None, modes=MODES, k: int = 10) -> list[ModeScore]:
    qs = qs if qs is not None else questions()
    out = []
    for mode in modes:
        s = ModeScore(mode)
        for q in qs:
            hits = query.search(con, q["q"], limit=k, mode=mode)
            if hits.mode != mode:
                raise RuntimeError(f"{mode} search is not available here: {hits.note}")
            rel = [relevant(q, h) for h in hits]
            first = next((i + 1 for i, r in enumerate(rel) if r), None)
            s.per_question.append({"q": q["q"], "first_relevant": first, "relevant_in_top": sum(rel),
                                   "top": [h.passage_id for h in hits]})
            s.hit1 += first == 1
            s.hit5 += bool(first and first <= 5)
            s.mrr10 += 1 / first if first else 0.0
            s.p10 += sum(rel) / k
        n = max(len(qs), 1)
        s.hit1, s.hit5, s.mrr10, s.p10 = (round(x / n, 3) for x in (s.hit1, s.hit5, s.mrr10, s.p10))
        out.append(s)
    return out
