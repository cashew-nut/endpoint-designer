"""`designer eval extract`: how well a configured model reads results.

The US label tables are the answer key. The deterministic parser already
reads every cell of them exactly, so a model is shown each table as plain
text (as it would see a table in an EPAR or a review) and asked for every
value with its row and column. Its answers are scored against the parser's:

* recall: the share of the table's values the model found;
* precision: the share of the model's values that are in the table, at the
  right row and column;
* quoted: the share of the model's values whose text appears in the table
  as given (the same verbatim rule the comment extractor uses).

Answers are cached like the build's, so a re-run costs nothing.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field

from . import llm
from .cache import Cache
from .parse import label as label_parse
from .scope import Scope
from .sources.fetch import label_key

TOOL = {
    "name": "record_table_values",
    "description": "Record every numeric result in the table, with its row and column.",
    "input_schema": {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "row": {"type": "string", "description": "the row label, as written"},
                        "column": {"type": "string",
                                   "description": "the column headers from top to bottom, joined with ' / '"},
                        "value": {"type": "string", "description": "the cell text, as written"},
                    },
                    "required": ["row", "column", "value"],
                },
            },
        },
        "required": ["values"],
    },
}

SYSTEM = ("You read results tables from drug labels. Record every numeric cell: its row label and its column "
          "headers exactly as written. Skip header cells and footnotes.")


@dataclass
class TableScore:
    product: str
    table: str
    gold: int
    predicted: int
    matched: int
    quoted: int
    seconds: float
    error: str | None = None


@dataclass
class EvalReport:
    model: str
    tables: list[TableScore] = field(default_factory=list)

    def totals(self) -> dict:
        g = sum(t.gold for t in self.tables)
        p = sum(t.predicted for t in self.tables)
        m = sum(t.matched for t in self.tables)
        q = sum(t.quoted for t in self.tables)
        return {"tables": len(self.tables), "gold": g, "predicted": p, "matched": m,
                "recall": m / g if g else 0.0, "precision": m / p if p else 0.0,
                "quoted": q / p if p else 0.0, "errors": sum(1 for t in self.tables if t.error)}


def render(table: label_parse.Table) -> str:
    """A table as plain text, one line per row, cells split by ' | '."""
    lines = [f"Table {table.number}: {table.caption}" if table.number else table.caption]
    for row in label_parse.grid(table.rows):
        lines.append(" | ".join(c.strip() for c in row))
    return "\n".join(lines)


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _num(s: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", (s or "").replace("−", "-"))
    return float(m.group(0)) if m else None


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def score(gold: list[label_parse.TableValue], predicted: list[dict], table_text: str) -> tuple[int, int]:
    """(matched, quoted): a predicted value matches an unused gold cell with
    the same number whose row and column words mostly agree."""
    used: set[int] = set()
    matched = quoted = 0
    norm_table = re.sub(r"\s+", " ", table_text)
    for p in predicted:
        v = str(p.get("value", ""))
        if v and re.sub(r"\s+", " ", v) in norm_table:
            quoted += 1
        num = _num(v)
        if num is None:
            continue
        rt, ct = _tokens(str(p.get("row", ""))), _tokens(str(p.get("column", "")))
        for i, g in enumerate(gold):
            if i in used or g.value_num is None or abs(g.value_num - num) > 1e-9:
                continue
            if _overlap(rt, _tokens(g.row_label)) >= 0.5 and _overlap(ct, _tokens(" ".join(g.column_path))) >= 0.5:
                used.add(i)
                matched += 1
                break
    return matched, quoted


def run(scope: Scope, cache: Cache, model: str | None, limit: int | None = None,
        log=lambda _m: None) -> EvalReport:
    cfg = llm.config_for("extract", model)
    if cfg.is_rules:
        raise llm.LLMError("the rules model is the parser itself, which is the answer key: "
                           "name a model with --model or DESIGNER_LLM_MODEL")
    report = EvalReport(cfg.describe())
    tables = []
    for p in scope.products:
        if not p.fda_brand:
            continue
        parsed = label_parse.parse_label(cache.read_json("openfda_label", label_key(p))["results"][0])
        secs = {s.number for s in parsed.sections_for(scope.indication_terms)}
        for t in parsed.tables:
            if t.number is not None and parsed.table_sections.get(t.number) in secs:
                gold = [v for v in label_parse.table_values(t, parsed.table_sections.get(t.number)) if v.value_num
                        is not None]
                if gold:
                    tables.append((p.product, t, gold))
    for product, t, gold in tables[:limit] if limit else tables:
        text = render(t)
        key = hashlib.sha256(json.dumps([cfg.provider, cfg.model, SYSTEM, text, TOOL], sort_keys=True)
                             .encode()).hexdigest()[:32]
        start = time.monotonic()
        err = None
        if cache.has("llm", key, "json"):
            ans = json.loads(cache.path("llm", key, "json").read_text())
        else:
            try:
                ans = llm.call_tool(cfg, system=SYSTEM, prompt=text, tool=TOOL, max_tokens=8000)
                cache.put("llm", key, "json", json.dumps(ans).encode(), f"model:{cfg.provider}/{cfg.model}")
            except llm.LLMError as exc:
                ans, err = {"values": []}, str(exc)
        values = ans.get("values") if isinstance(ans.get("values"), list) else []
        matched, quoted = score(gold, values, text)
        ts = TableScore(product, f"Table {t.number}", len(gold), len(values), matched, quoted,
                        round(time.monotonic() - start, 1), err)
        log(f"{product} {ts.table}: {matched}/{len(gold)} found, {len(values)} given"
            + (f" (error: {err})" if err else ""))
        report.tables.append(ts)
    return report
