"""`designer eval extract`: a model's table reading scored against the parser."""
from __future__ import annotations

from endpoint_designer import evaluate, llm
from endpoint_designer.cache import Cache
from endpoint_designer.scope import get_scope


def test_scores_a_model_against_the_label_tables(fixture_cache, monkeypatch):
    def fake(cfg, *, system, prompt, tool, max_tokens=0, **kw):
        # Read the first two body rows of the rendered table back, and add one value that isn't there.
        lines = prompt.splitlines()
        header, rows = lines[1], [ln for ln in lines[2:] if any(ch.isdigit() for ch in ln)][:2]
        out = []
        for ln in rows:
            cells = ln.split(" | ")
            for i, cell in enumerate(cells[1:], start=1):
                out.append({"row": cells[0], "column": header.split(" | ")[i] if i < len(header.split(" | ")) else "",
                            "value": cell})
        out.append({"row": "Made-up row", "column": "Nowhere", "value": "99.9%"})
        return {"values": out}

    monkeypatch.setattr(llm, "call_tool", fake)
    monkeypatch.setenv("DESIGNER_LLM_API_KEY", "test")
    report = evaluate.run(get_scope("dupixent"), Cache(fixture_cache), "claude-sonnet-5-5", limit=2)
    t = report.totals()
    assert t["tables"] == 2 and t["gold"] > t["matched"] > 0
    assert 0 < t["precision"] < 1 and t["recall"] < 1


def test_rules_has_nothing_to_score(fixture_cache):
    import pytest

    with pytest.raises(llm.LLMError, match="answer key"):
        evaluate.run(get_scope("dupixent"), Cache(fixture_cache), "rules")
