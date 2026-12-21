"""Reading per-arm results out of PubMed abstracts: the rules baseline in
`parse/abstract.py`, or a configured model (DESIGNER_LLM_* with the
`extract` role, as for regulator comments).

A model's value is kept only if its quote is in the abstract word for word
and the number is in its quote. Answers are cached in `cache/llm/`, so a
rebuild makes no calls, and `build --offline` makes none at all.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import llm
from .cache import Cache
from .comments import _configured
from .parse.abstract import Abstract, AbstractValue, read_values
from .parse.regulator import norm_quote, quote_in

SYSTEM = ("You read the abstract of a clinical trial publication and list the result it reports for each arm: "
          "one entry per arm, per endpoint, per trial. Copy numbers exactly as printed. Leave out differences "
          "between arms, ratios, confidence intervals, p-values and adverse events.")

TOOL = {
    "name": "report_arm_results",
    "description": "Every per-arm result in the abstract.",
    "input_schema": {
        "type": "object",
        "properties": {"results": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "trial": {"type": "string", "description": "the trial's name or NCT id as the abstract gives it; "
                                                           "empty if the abstract reports one trial"},
                "endpoint": {"type": "string", "description": "what was measured, in the abstract's words, e.g. "
                                                              "'EASI-75 response' or 'annualized rate of moderate "
                                                              "or severe exacerbations'"},
                "week": {"type": "string", "description": "the week of the result, e.g. '16'; empty if none"},
                "population": {"type": "string", "description": "a restricted population or analysis, e.g. "
                                                                "'former smokers'; empty for the main analysis"},
                "arm": {"type": "string", "description": "the arm, as the abstract names it"},
                "value": {"type": "string", "description": "the arm's value exactly as printed, e.g. '42%' or "
                                                           "'1.34'"},
                "unit": {"type": "string", "enum": ["%", "events", "points", "other"]},
                "count": {"type": "integer", "description": "number of responders, if printed"},
                "n": {"type": "integer", "description": "the arm's denominator, if printed"},
                "quote": {"type": "string", "description": "the sentence the value is in, copied verbatim"},
            },
            "required": ["endpoint", "arm", "value", "quote"],
        }}},
        "required": ["results"],
    },
}


@dataclass
class Stats:
    abstracts: int = 0
    values: int = 0
    dropped_quote: int = 0
    skipped_offline: int = 0
    skipped_budget: int = 0


class AbstractReader:
    def __init__(self, cache: Cache, *, offline: bool = False, model: str | None = None, log=lambda _m: None,
                 estimate=None):
        self.cache, self.offline, self.log = cache, offline, log
        self.cfg = _configured("extract", model)
        self._model_calls = llm.CachedModel(self.cfg, cache, offline=offline, log=log, estimate=estimate)
        self.stats = Stats()

    def describe(self) -> str:
        return "rules baseline" if self.cfg.is_rules else self.cfg.describe()

    @property
    def method(self) -> str:
        return "rules" if self.cfg.is_rules else f"llm:{self.cfg.model}"

    def prefetch(self, items: list[tuple[Abstract, dict[str, str]]]) -> None:
        """Ask the model about these (abstract, trial names) now, several at
        once, so that `read` finds the answers cached."""
        if not self.cfg.is_rules and (not self.offline or self._model_calls.estimate is not None):
            self._model_calls.map(lambda it: self._ask(_prompt(*it)), items)

    def read(self, ab: Abstract, trial_names: dict[str, str], arm_terms: tuple[str, ...]) -> list[AbstractValue]:
        self.stats.abstracts += 1
        values = read_values(ab, trial_names, arm_terms) if self.cfg.is_rules else self._model(ab, trial_names)
        self.stats.values += len(values)
        self.stats.skipped_offline = self._model_calls.skipped_offline
        self.stats.skipped_budget = self._model_calls.skipped_budget
        return values

    def _model(self, ab: Abstract, trial_names: dict[str, str]) -> list[AbstractValue]:
        ans = self._ask(_prompt(ab, trial_names))
        out = []
        linked = [n for n in ab.nct_ids if n in set(trial_names.values())]
        for r in (ans or {}).get("results", []):
            quote, value = str(r.get("quote") or ""), str(r.get("value") or "")
            num = re.search(r"-?\d+(?:[.·]\d+)?", value.replace("−", "-"))
            if not num or not quote_in(quote, ab.text) or norm_quote(num.group(0)) not in norm_quote(quote):
                self.stats.dropped_quote += 1
                continue
            trial = trial_names.get(str(r.get("trial") or "").strip()) or (linked[0] if len(linked) == 1 else None)
            week = str(r.get("week") or "").strip()
            unit = r.get("unit") if r.get("unit") in ("%", "events", "points") else None
            val = num.group(0).replace("·", ".")
            out.append(AbstractValue(
                trial, f"{r.get('endpoint')}{' at Week ' + week if week else ''}", str(r.get("arm") or ""),
                val, float(val), unit, r.get("n") if isinstance(r.get("n"), int) else None,
                r.get("count") if isinstance(r.get("count"), int) else None, quote,
                str(r.get("population") or "").strip() or None, method=f"llm:{self.cfg.model}"))
        return out

    def _ask(self, prompt: str) -> dict | None:
        return self._model_calls.ask(system=SYSTEM, prompt=prompt, tool=TOOL, max_tokens=3000)


def _prompt(ab: Abstract, trial_names: dict[str, str]) -> str:
    return (f"Trials this abstract may report: {', '.join(sorted(set(trial_names)))}\n\n"
            f"Title: {ab.title}\n\n" + "\n".join(f"{lab + ': ' if lab else ''}{t}" for lab, t in ab.sections))
