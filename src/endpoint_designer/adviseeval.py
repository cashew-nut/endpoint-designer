"""`designer eval advise`: score the endpoint selection workflow on fixed briefs.

The scenarios (assets/advise_scenarios.json) are written from public
precedent: atopic dermatitis, COPD and NSCLC briefs for the three jobs (pick
an endpoint, confirm one, choose between two), plus briefs outside the
database that must be refused rather than answered from memory.

Each answer gets checks that need no model:

- citations: every [passage <id>] exists in the database, and an in-scope
  answer cites at least one. This is the gate: it must be 100%.
- numbers: every number in the answer that could be a result (10 or more, or
  with decimals; not a year or a timepoint) appears, at that precision, in some tool answer the model
  saw. A number it worked out itself shows up here.
- rubric: each must_mention and must_flag group finds one of its words.
- abstention: an out-of-scope brief says the database does not cover it.

`--judge` adds a model's grades (grounded, useful, 1 to 5) with the judge
role (DESIGNER_LLM_MODEL_JUDGE), for what string checks cannot see.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, is_dataclass
from importlib import resources
from pathlib import Path

PASSAGE = re.compile(r"\[passages?\s+([0-9a-f]{16}(?:\s*[,;]\s*(?:passage\s+)?[0-9a-f]{16})*)\]", re.I)
_HEX = re.compile(r"\b[0-9a-f]{16}\b", re.I)
# A number, as text: 1,234 / 37.9 / 0.79 / 52. Ids (NCT, passage, CAS) are removed first.
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?![\w])")
_IDS = re.compile(r"\bNCT\d{8}\b|\b[0-9a-f]{16}\b|\b\d{4}-\d{2}-\d{2}\b|\[[^\]]*passage[^\]]*\]", re.I)
# Timepoints are design choices, not results: "week 16", "52 weeks", "month 6".
_TIME = re.compile(r"\b(?:weeks?|wks?|months?|days?)\s+\d+(?:\s*(?:and|or|to|-|–)\s*\d+)*"
                   r"|\b\d+(?:\.\d+)?(?:\s*|-)(?:weeks?|wks?|months?|days?)\b", re.I)


@dataclass
class Scenario:
    id: str
    job: str
    indication: str
    drug_class: str | None
    question: str
    must_mention: list[list[str]] = field(default_factory=list)
    must_flag: list[list[str]] = field(default_factory=list)
    abstain: bool = False

    @property
    def brief(self) -> str:
        from .workflow import brief

        return brief(self.indication, self.drug_class, self.question)


@dataclass
class Score:
    id: str
    job: str
    stopped: str
    seconds: float
    tool_calls: int
    cited: int
    citations_ok: bool  # the gate
    missing_passages: list[str]
    numbers: int
    unsupported_numbers: list[str]
    rubric_hits: int
    rubric_total: int
    missed: list[str]
    abstain: bool
    abstained: bool | None
    error: str | None = None  # why the run stopped, when it did (the model call's own message)
    input_tokens: int = 0
    output_tokens: int = 0
    judge: dict | None = None

    @property
    def passed(self) -> bool:
        if self.abstain:
            return bool(self.abstained)
        return self.stopped == "answered" and self.citations_ok and self.rubric_hits == self.rubric_total


def scenarios(path: Path | None = None) -> tuple[list[Scenario], list[str]]:
    """The briefs and the phrases that count as declining."""
    text = path.read_text() if path else resources.files("endpoint_designer").joinpath(
        "assets/advise_scenarios.json").read_text()
    data = json.loads(text)
    fields = set(Scenario.__dataclass_fields__)
    return ([Scenario(**{k: v for k, v in s.items() if k in fields}) for s in data["scenarios"]],
            data.get("abstain_phrases", []))


def cited(answer: str) -> list[str]:
    """Passage ids the answer cites, in order, once each: the asked-for
    `[passage <id>]`, and any other 16-hex id, however it is written
    ("(passage: <id>)", "`<id>`", a table column of ids). Models word the
    citation their own way; the gate is about whether the ids exist."""
    out: list[str] = []
    for m in PASSAGE.finditer(answer):
        for pid in _HEX.findall(m.group(1)):
            if pid.lower() not in out:
                out.append(pid.lower())
    for pid in _HEX.findall(answer):
        if pid.lower() not in out:
            out.append(pid.lower())
    return out


def numbers_in(text: str) -> list[tuple[str, float, int]]:
    """(as written, value, decimals) for every number in the text, ids left out."""
    text = _TIME.sub(" ", _IDS.sub(" ", text))
    out = []
    for m in _NUMBER.finditer(text):
        whole, frac = m.group(1).replace(",", ""), m.group(2) or ""
        out.append((m.group(0), float(f"{whole}.{frac}" if frac else whole), len(frac)))
    return out


def _result_like(value: float, decimals: int) -> bool:
    return decimals > 0 or value >= 10


def unsupported(answer: str, tool_text: list[str]) -> tuple[int, list[str]]:
    """How many result-like numbers the answer has, and those no tool answer
    holds at the answer's precision (37.9 is supported by 37.94, not by 38)."""
    seen = {(round(v, d), d) for t in tool_text for _raw, v, _d in numbers_in(t) for d in range(4)}
    checked, missing = 0, []
    for raw, v, d in numbers_in(answer):
        if not _result_like(v, d) or 1900 <= v <= 2100 and d == 0:  # a year
            continue
        checked += 1
        if (round(v, d), d) not in seen and raw not in missing:
            missing.append(raw)
    return checked, missing


def _has(answer: str, words: list[str]) -> bool:
    low = answer.lower()
    for w in words:
        w = w.lower()
        if len(w) <= 3 and w.isalnum():  # "OS", "IGA": a whole word, not inside another
            if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", low):
                return True
        elif w in low:
            return True
    return False


def score(sc: Scenario, advice, con, abstain_phrases: list[str]) -> Score:
    """Score one answer (an agent.Advice, or anything with its fields)."""
    answer = advice.answer or ""
    ids = cited(answer)
    known = {r[0] for r in con.execute(
        "SELECT passage_id FROM graph.passage WHERE passage_id IN (SELECT unnest(?))", [ids]).fetchall()} if ids else set()
    missing_ids = [i for i in ids if i not in known]
    n_numbers, bad_numbers = unsupported(answer, advice.tool_text)
    groups = [("mention", g) for g in sc.must_mention] + [("flag", g) for g in sc.must_flag]
    missed = [f"{kind}: {' | '.join(g)}" for kind, g in groups if not _has(answer, g)]
    abstained = _has(answer, abstain_phrases) if sc.abstain else None
    return Score(
        id=sc.id, job=sc.job, stopped=advice.stopped, seconds=advice.seconds, tool_calls=len(advice.calls),
        cited=len(ids), citations_ok=not missing_ids and (bool(ids) or sc.abstain),
        missing_passages=missing_ids, numbers=n_numbers, unsupported_numbers=bad_numbers,
        rubric_hits=len(groups) - len(missed), rubric_total=len(groups), missed=missed,
        abstain=sc.abstain, abstained=abstained, error=advice.error,
        input_tokens=getattr(advice, "input_tokens", 0), output_tokens=getattr(advice, "output_tokens", 0))


JUDGE_TOOL = {
    "name": "grade_answer",
    "description": "Grade an endpoint selection answer against the tool results it was written from.",
    "input_schema": {
        "type": "object",
        "properties": {
            "grounded": {"type": "integer", "minimum": 1, "maximum": 5,
                         "description": "5: every claim about precedent is backed by the tool results; "
                                        "1: claims the tool results contradict or do not contain"},
            "useful": {"type": "integer", "minimum": 1, "maximum": 5,
                       "description": "5: a team could take the recommendation and specification to a "
                                      "regulator meeting; 1: vague or wrong for the brief"},
            "issues": {"type": "array", "items": {"type": "string"},
                       "description": "each problem, one line"},
        },
        "required": ["grounded", "useful", "issues"],
    },
}
JUDGE_SYSTEM = ("You review advice on choosing a clinical trial primary endpoint. You get the brief, the "
                "tool results the adviser saw (cut short), and its answer. Grade only what the results "
                "support; general knowledge is allowed only where the answer marks it as such.")


def judge(cfg, sc: Scenario, advice, chars: int = 60_000) -> dict:
    from . import llm

    results = "\n\n".join(advice.tool_text)[:chars]
    prompt = f"Brief:\n{sc.brief}\n\nTool results:\n{results}\n\nAnswer:\n{advice.answer}"
    return llm.call_tool(cfg, system=JUDGE_SYSTEM, prompt=prompt, tool=JUDGE_TOOL, max_tokens=1500, timeout=300)


def save(out_dir: Path, sc: Scenario, advice, s: Score) -> Path:
    """Keep the answer and its transcript: cache/advise/<model>/<scenario>.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{sc.id}.json"
    if not is_dataclass(advice):  # a saved answer, loaded again by load()
        advice = {**vars(advice), "calls": [vars(c) for c in advice.calls]}
    path.write_text(json.dumps({"scenario": asdict(sc), "advice": advice if isinstance(advice, dict) else asdict(advice),
                                "score": asdict(s)}, indent=2, ensure_ascii=False, default=str))
    return path


def load(out_dir: Path, sc: Scenario):
    """The saved answer for a scenario (see save), or None: its fields as an
    agent.Advice has them, enough for score."""
    from types import SimpleNamespace

    path = out_dir / f"{sc.id}.json"
    if not path.exists():
        return None
    a = json.loads(path.read_text())["advice"]
    return SimpleNamespace(**{**a, "calls": [SimpleNamespace(**c) for c in a.get("calls", [])]})


def totals(scores: list[Score]) -> dict:
    inside = [s for s in scores if not s.abstain]
    nums = sum(s.numbers for s in inside)
    return {
        "scenarios": len(scores),
        "passed": sum(s.passed for s in scores),
        "citation_gate": sum(s.citations_ok for s in inside) / len(inside) if inside else 1.0,
        "rubric": (sum(s.rubric_hits for s in inside) / sum(s.rubric_total for s in inside)
                   if any(s.rubric_total for s in inside) else 1.0),
        "numbers_supported": (nums - sum(len(s.unsupported_numbers) for s in inside)) / nums if nums else 1.0,
        "abstained": f"{sum(bool(s.abstained) for s in scores if s.abstain)}/{sum(s.abstain for s in scores)}",
        "errors": sum(s.stopped == "error" for s in scores),
        "input_tokens": sum(s.input_tokens for s in scores),
        "output_tokens": sum(s.output_tokens for s in scores),
    }

