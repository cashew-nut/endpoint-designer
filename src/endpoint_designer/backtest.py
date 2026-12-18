"""`designer eval backtest`: would the workflow have chosen what the sponsor chose?

For a product whose pivotal trials and regulatory outcome are known, copy the
database without that product (its trials, results, documents, decisions,
regulator comments, and every passage that names it), run its brief through
the workflow on the copy, and score the recommendation against what the
sponsor registered and the regulators accepted.

The truth comes from the full database: the hidden product's primary
endpoints, their timepoints and criteria, and whether the label and SmPC
report them. Two things can still leak, and both are reported rather than
hidden: the knowledge base's vocabulary names example drugs in its class
definitions, and the model may know the product from its training. An answer
that names the hidden product or its trials is flagged.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path

import duckdb

from . import query


@dataclass
class Case:
    id: str
    product: str  # brand or INN, as the database has it
    indication: str
    drug_class: str
    question: str
    must_mention: list[list[str]] = field(default_factory=list)  # what the sponsor chose, in words
    must_flag: list[list[str]] = field(default_factory=list)
    note: str = ""

    @property
    def brief(self) -> str:
        from .workflow import brief

        return brief(self.indication, self.drug_class, self.question)


def cases(path: Path | None = None) -> list[Case]:
    text = path.read_text() if path else resources.files("endpoint_designer").joinpath(
        "assets/backtest_cases.json").read_text()
    names = set(Case.__dataclass_fields__)
    return [Case(**{k: v for k, v in c.items() if k in names}) for c in json.loads(text)["cases"]]


@dataclass
class Hidden:
    product: str
    names: list[str]  # brand, INN, codes and trial acronyms: none may appear in the copy or, ideally, the answer
    trials: list[str]
    removed: dict[str, int]
    truth: list[dict]  # the hidden product's primary endpoints, from the full database


def hide(src: Path, dst: Path, product: str) -> Hidden:
    """Copy `src` to `dst` without `product`. Returns what was removed and the truth to score against."""
    con = duckdb.connect(str(src), read_only=True)
    p = con.execute("SELECT product_id, name, inn FROM graph.product WHERE lower(name) = lower(?) "
                    "OR lower(inn) = lower(?)", [product, product]).fetchone()
    if not p:
        con.close()
        raise query.NotFound(f"no product {product!r} in this database")
    pid, name, inn = p
    truth = query._rows(con, """
        SELECT t.trial_id AS nct, t.acronym, te.registered_text, te.time_frame, ep.measurement_id, ep.form_id,
               ep.named_endpoint_id, ep.threshold_components, ep.timepoint, t.control
        FROM graph.edge e JOIN graph.trial t ON t.trial_id = e.dst_id
        JOIN graph.trial_endpoint te ON te.trial_id = t.trial_id AND te.level = 'primary'
        JOIN graph.endpoint ep USING (endpoint_id)
        WHERE e.src_type = 'product' AND e.src_id = ? AND e.rel = 'TESTED_IN'
          AND (t.phases LIKE '%2%' OR t.phases LIKE '%3%')
        ORDER BY t.trial_id""", (pid,))
    con.close()

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    con = duckdb.connect(str(dst))
    try:
        removed = _remove(con, pid)
        trials = [r[0] for r in con.execute("SELECT * FROM _hidden_trials").fetchall()]
        acronyms = [a for (a,) in duckdb.connect(str(src), read_only=True).execute(
            "SELECT acronym FROM graph.trial WHERE trial_id IN (SELECT unnest(?)) AND acronym IS NOT NULL",
            [trials]).fetchall()]
        con.execute("DROP TABLE _hidden_trials")
        con.execute("CHECKPOINT")
    finally:
        con.close()
    names = sorted({n for n in (name, inn, *acronyms) if n and len(n) > 3})
    return Hidden(product=name, names=names, trials=trials, removed=removed, truth=truth)


def _remove(con, pid: str) -> dict[str, int]:
    """Delete a product and everything that is only its, then every passage that still names it."""
    name, inn = con.execute("SELECT name, inn FROM graph.product WHERE product_id = ?", [pid]).fetchone()
    q = con.execute
    q("""CREATE TEMP TABLE _hidden_trials AS
         SELECT dst_id AS trial_id FROM graph.edge WHERE src_type = 'product' AND rel = 'TESTED_IN' AND src_id = ?
         EXCEPT
         SELECT dst_id FROM graph.edge WHERE src_type = 'product' AND rel = 'TESTED_IN' AND src_id <> ?""",
      [pid, pid])
    q("CREATE TEMP TABLE _apps AS SELECT application_id FROM graph.application WHERE product_id = ?", [pid])
    q("CREATE TEMP TABLE _decisions AS SELECT decision_id FROM graph.decision "
      "WHERE application_id IN (SELECT application_id FROM _apps)")
    # Documents that are only this product's: linked to it alone (its labels, SmPC, reports, its trials' registry
    # records), filed under its applications or decisions, and publications about its trials only.
    q("""CREATE TEMP TABLE _docs AS
         SELECT doc_id FROM graph.document_product GROUP BY doc_id HAVING bool_and(product_id = ?)
         UNION SELECT dst_id FROM graph.edge WHERE rel = 'HAS_DOCUMENT'
               AND src_id IN (SELECT application_id FROM _apps UNION SELECT decision_id FROM _decisions)
         UNION SELECT doc_id FROM graph.publication WHERE pmid IN (
               SELECT src_id FROM graph.edge WHERE src_type = 'publication' AND rel = 'ABOUT_TRIAL'
               GROUP BY src_id HAVING bool_and(dst_id IN (SELECT trial_id FROM _hidden_trials)))""", [pid])
    # Passages: the documents', plus any elsewhere that names the product (the EMA medicines report row,
    # another product's assessment report comparing with it).
    words = [w for w in {name, inn} if w and len(w) > 3]
    pattern = "(?i)\\b(" + "|".join(re.escape(w) for w in words) + ")\\b"
    q("""CREATE TEMP TABLE _passages AS
         SELECT passage_id FROM graph.passage WHERE doc_id IN (SELECT doc_id FROM _docs)
         UNION SELECT passage_id FROM graph.passage WHERE regexp_matches(text, ?)""", [pattern])
    removed: dict[str, int] = {}

    def delete(table: str, where: str, params=()):
        before = q(f"SELECT count(*) FROM graph.{table}").fetchone()[0]
        q(f"DELETE FROM graph.{table} WHERE {where}", params)
        removed[table] = removed.get(table, 0) + before - q(f"SELECT count(*) FROM graph.{table}").fetchone()[0]

    hidden_trial = "trial_id IN (SELECT trial_id FROM _hidden_trials)"
    gone_passage = "passage_id IN (SELECT passage_id FROM _passages)"
    q("CREATE TEMP TABLE _tes AS SELECT trial_endpoint_id FROM graph.trial_endpoint WHERE " + hidden_trial)
    q("CREATE TEMP TABLE _results AS SELECT result_id FROM graph.result WHERE " + hidden_trial + " OR "
      + gone_passage)
    q("CREATE TEMP TABLE _comments AS SELECT comment_id FROM graph.comment WHERE product_id = ? OR "
      + gone_passage, [pid])
    q("CREATE TEMP TABLE _pubs AS SELECT pmid FROM graph.publication WHERE doc_id IN (SELECT doc_id FROM _docs)")
    q("CREATE TEMP TABLE _other AS "
      "SELECT effect_id AS id FROM graph.effect WHERE " + hidden_trial + " OR " + gone_passage +
      " UNION SELECT arm_id FROM graph.arm WHERE " + hidden_trial +
      " UNION SELECT population_id FROM graph.population WHERE " + hidden_trial +
      " UNION SELECT analysis_id FROM graph.analysis WHERE " + hidden_trial +
      " UNION SELECT obligation_id FROM graph.obligation WHERE decision_id IN (SELECT decision_id FROM _decisions)")
    q("""CREATE TEMP TABLE _ids AS
         SELECT ? AS id UNION SELECT trial_id FROM _hidden_trials UNION SELECT application_id FROM _apps
         UNION SELECT decision_id FROM _decisions UNION SELECT doc_id FROM _docs
         UNION SELECT trial_endpoint_id FROM _tes UNION SELECT result_id FROM _results
         UNION SELECT comment_id FROM _comments UNION SELECT pmid FROM _pubs UNION SELECT id FROM _other""", [pid])

    delete("edge", "src_id IN (SELECT id FROM _ids) OR dst_id IN (SELECT id FROM _ids)")
    delete("result", "result_id IN (SELECT result_id FROM _results)")
    delete("effect", hidden_trial + " OR " + gone_passage)
    delete("comment", "comment_id IN (SELECT comment_id FROM _comments)")
    delete("trial_endpoint", "trial_endpoint_id IN (SELECT trial_endpoint_id FROM _tes)")
    for table in ("trial_facet", "arm", "population", "analysis"):
        delete(table, hidden_trial)
    delete("trial", hidden_trial)
    delete("obligation", "decision_id IN (SELECT decision_id FROM _decisions)")
    delete("decision", "decision_id IN (SELECT decision_id FROM _decisions)")
    delete("application", "application_id IN (SELECT application_id FROM _apps)")
    delete("publication", "pmid IN (SELECT pmid FROM _pubs)")
    delete("document_product", "product_id = ? OR doc_id IN (SELECT doc_id FROM _docs)", [pid])
    delete("passage", gone_passage)
    delete("document", "doc_id IN (SELECT doc_id FROM _docs)")
    delete("product", "product_id = ?", [pid])
    return {k: v for k, v in removed.items() if v}


@dataclass
class Outcome:
    id: str
    product: str
    stopped: str
    seconds: float
    tool_calls: int
    rubric_hits: int
    rubric_total: int
    missed: list[str]
    cited: int
    citations_ok: bool
    missing_passages: list[str]
    leaked: list[str]  # hidden names the answer used: from the model's own knowledge
    truth: list[dict]
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def agrees(self) -> bool:
        return self.stopped in ("answered", "truncated") and self.rubric_hits == self.rubric_total


def score(case: Case, hidden: Hidden, advice, con) -> Outcome:
    from .adviseeval import Scenario
    from .adviseeval import score as advise_score

    sc = Scenario(case.id, "pick", case.indication, case.drug_class, case.question,
                  must_mention=case.must_mention, must_flag=case.must_flag)
    s = advise_score(sc, advice, con, [])
    low = (advice.answer or "").lower()
    leaked = [n for n in hidden.names if re.search(rf"(?<![a-z0-9]){re.escape(n.lower())}(?![a-z0-9])", low)]
    return Outcome(id=case.id, product=hidden.product, stopped=advice.stopped, seconds=advice.seconds,
                   tool_calls=len(advice.calls), rubric_hits=s.rubric_hits, rubric_total=s.rubric_total,
                   missed=s.missed, cited=s.cited, citations_ok=s.citations_ok,
                   missing_passages=s.missing_passages, leaked=leaked, truth=hidden.truth, error=advice.error,
                   input_tokens=advice.input_tokens, output_tokens=advice.output_tokens)


def save(out_dir: Path, case: Case, hidden: Hidden, advice, outcome: Outcome) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{case.id}.json"
    path.write_text(json.dumps({"case": asdict(case), "hidden": asdict(hidden), "advice": asdict(advice),
                                "outcome": asdict(outcome)}, indent=2, ensure_ascii=False, default=str))
    return path
