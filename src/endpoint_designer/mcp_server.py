"""`designer mcp`: the precedent database as a read-only MCP server (stdio), so
Claude Desktop or Claude Code on the laptop can ask it questions.

Each tool is a query function from `query.py`, the same one a CLI command
prints. Answers are compact JSON: every number and every regulator comment
carries a `passage_id`, and `get_passage` returns that passage verbatim with
its document, locator and URL, so the model can quote instead of paraphrase.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import graph_app, query, selection, usdm, workflow

INSTRUCTIONS = """\
A local, pre-built database of regulatory precedent for clinical trial endpoints
(atopic dermatitis, COPD and NSCLC) and the FDA and EMA guidance for them. It links products to their FDA and EMA decisions,
their pivotal trials, each trial's registered endpoints (conformed to a shared
vocabulary of measurements), the numbers reported for each arm by
ClinicalTrials.gov, the FDA label, the EU SmPC and published abstracts, and
what the CHMP or FDA said about the endpoints in assessment reports. Products in
development (no label, no authorisation) are included, with their registry
records and published results, so they can be tracked before approval. Nothing is fetched at question time:
the answer is as of the database's build date (`describe_database`).

How to answer well:
- Start with `describe_database` to see which products, indications and trials
  exist. Then `find_precedent` for "who used this endpoint", `trace_product` for
  one product's whole record, `get_trial` / `compare_trials` for trials, and
  `get_regulatory_comments` for what regulators said.
- `search_evidence` reads everything else: every paragraph of the EMA
  assessment reports (and FDA reviews, where built), the label and SmPC text,
  registry descriptions and eligibility, and abstracts, by words and by meaning.
  Use it for "why" and "what did they say about" questions, then quote the
  passages it returns.
- `find_guidance` lists the FDA guidances and EMA guidelines for an indication
  (COPD, oncology, and statistics guidance for every trial) and finds the
  paragraphs that answer a question. Cite guidance as guidance, with its status:
  a draft is not the agency's settled view. A paragraph found by search is evidence of what the
  document says, not a structured fact: say which document and page it is from.
- Evidence grades, strongest first: FDA label or EU SmPC (regulator-reviewed),
  then ClinicalTrials.gov results (sponsor-posted), then publication (a
  journal abstract, read by rules or a model; pre-regulatory). Say which source
  a number comes from. Where sources differ, report each.
- Each value is a line "arm: value unit (n=…) · source · passage <id>", and
  each comment has a `passage_id`. Call `get_passage` with that id for the
  exact wording, document, locator and URL before quoting, and cite them.
- Regulator comments are sentences kept by rules or a model and checked to be
  verbatim; the `stance` is a classification, so read the quote.
- EMA "authorised" dates are the first marketing authorisation of the product,
  not the variation that added the indication.
- `show_graph` puts the interactive graph in front of the user, around a product,
  trial, measurement or indication. Use it when they ask to see or explore, or
  when who-used-what is easier seen than read.
- If a product, trial or endpoint is not in the database, say so: do not fill
  the gap from memory without saying that you are.

Choosing and specifying a primary endpoint (from an indication and a drug
class, or to confirm or compare candidates) has its own workflow: the
`select_endpoint` prompt. Its tools: `resolve_brief` (the brief's words as
terms), `endpoint_landscape` (every primary endpoint in an indication, the
candidates), `describe_endpoint` (instrument facts and variants),
`planning_numbers` (comparator and active results, sample-size sketch),
`check_design` (a draft endpoint against precedent, dimension by dimension)
and `specify_usdm` (the chosen endpoint as a USDM 4.0 objective, endpoint and
estimand).
"""

_READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


class IntercurrentEvent(BaseModel):
    event: str = Field(description="e.g. 'use of rescue medication', 'treatment discontinuation'")
    strategy: Literal["treatment_policy", "composite", "hypothetical", "while_on_treatment", "principal_stratum"]
    rationale: str | None = Field(default=None, description="why this strategy, in a line")


def create_server(db_path: Path | str) -> MCPServer:
    db = Path(db_path).expanduser().resolve()
    @contextmanager
    def connection():
        if not db.exists():
            raise ToolError(f"no database at {db}: run `uv run designer build` first")
        # A connection per call, closed straight after, so a rebuild is never
        # blocked by an idle server holding the file.
        try:
            con = query.connect(db)
        except query.StaleDatabase as exc:
            raise ToolError(exc.args[0]) from exc
        try:
            yield con
        except query.NotFound as exc:  # an unknown product, trial, measurement or passage
            raise ToolError(exc.args[0] if exc.args else str(exc)) from exc
        finally:
            con.close()

    server = MCPServer("endpoint-designer", instructions=INSTRUCTIONS, log_level="WARNING",
                       description="Regulatory precedent for clinical endpoints, from a local DuckDB file.",
                       extensions=[graph_app.graph_app(db, connection)])

    @server.tool(annotations=_READ_ONLY)
    def describe_database() -> str:
        """What the database holds: its build date, each indication with its products (FDA and EMA standing for that
        indication) and their trials, and row counts. Call this first."""
        with connection() as con:
            return _out(query.overview(con))

    @server.tool(annotations=_READ_ONLY)
    def find_precedent(
        measurement: Annotated[str, Field(description="what is measured: a vocabulary id, synonym or word, e.g. "
                                                      "IGA, EASI, EASI-75, PP-NRS, exacerbation, FEV1, SGRQ, ORR; "
                                                      "in oncology also a named endpoint: PFS, OS, DoR, EFS")],
        indication: Annotated[str | None, Field(description="only trials in this indication: atopic_dermatitis, "
                                                            "copd, nsclc, or a word of its name")] = None,
        primary_only: Annotated[bool, Field(description="only primary endpoints")] = False,
        form: Annotated[str | None, Field(description="only this endpoint form, e.g. responder_proportion, "
                                                      "change_from_baseline, percent_change_from_baseline, "
                                                      "event_rate")] = None,
        week: Annotated[str | None, Field(description="only this timepoint value, e.g. 16 or 52")] = None,
        exact: Annotated[bool, Field(description="only the named measurement, not others of the same concept "
                                                 "(IGA also finds vIGA-AD unless exact)")] = False,
        biomarker: Annotated[str | None, Field(description="oncology: only trials in this biomarker group, e.g. "
                                                           "KRAS G12C, EGFR (every EGFR alteration), PD-L1 TPS")] = None,
        line: Annotated[str | None, Field(description="oncology: only trials in this line of therapy: first, "
                                                      "second (and later), later")] = None,
        setting: Annotated[str | None, Field(description="oncology: only trials in this setting: metastatic, "
                                                         "adjuvant, neoadjuvant, perioperative, consolidation, "
                                                         "stage_iii")] = None,
        drug_class: Annotated[str | None, Field(description="only products of this drug class, e.g. 'IL-13 "
                                                            "inhibitor', 'JAK inhibitor', 'KRAS G12C inhibitor'; "
                                                            "when none has the endpoint, its family (parent class), "
                                                            "then every class, as class_level says")] = None,
        limit: Annotated[int, Field(description="most endpoints to return; primary endpoints come first",
                                    ge=1, le=200)] = 40,
    ) -> str:
        """Every registered trial endpoint on a measurement (oncology: or a named endpoint such as PFS), across
        products, grouped by indication and product, with each product's FDA and EMA standing for that indication
        (accelerated approval, conditional MA, withdrawal), the conformed endpoint (form, timepoint, responder
        criterion), each arm's numbers from every source and, in oncology, hazard ratios and the trial's biomarker,
        line and setting. Also the regulator comments on that measurement or named endpoint, ODAC included."""
        with connection() as con:
            kw = dict(levels=("primary",) if primary_only else ("primary", "secondary"), form=form, week=week,
                      same_concept=not exact, indication=indication, biomarker=biomarker, line=line, setting=setting)
            if drug_class:
                p, level, cls = selection.precedent_by_class(con, measurement, drug_class, **kw)
                return _out({"class_level": level, "drug_class": cls, **_precedent(p, limit)})
            p = query.precedent(con, measurement, **kw)
            return _out(_precedent(p, limit))

    @server.tool(annotations=_READ_ONLY)
    def trace_product(
        product: Annotated[str, Field(description="INN or brand name, e.g. dupilumab or Dupixent")],
        include_secondary: Annotated[bool, Field(description="also secondary endpoints that have numbers")] = False,
    ) -> str:
        """One product's whole record: FDA and EMA decisions with dates and indications (oncology: accelerated
        approvals and conditional authorisations with their basis, obligations and conversion or withdrawal, and
        FDA's surrogate endpoints for the indication), the authorised indication text, every trial with the label sentence that cites it, primary endpoints (optionally secondary) with each
        arm's numbers from every source, publications, and the regulator comments on its endpoints."""
        with connection() as con:
            t = query.trace(con, product, ("primary", "secondary") if include_secondary else ("primary",))
            return _out({
                "product": _drop_none({k: t.product.get(k) for k in ("name", "inn", "drug_class_id", "development")}),
                "decisions": [_drop_none({k: v for k, v in d.items() if v != [] and k != "decision_id"})
                              for d in t.decisions],
                "indication_text": [_drop_none(d) for d in t.indication_passages],
                **({"fda_surrogate_endpoints": t.surrogates} if t.surrogates else {}),
                "trials": [_trial(tr, publications=2) for tr in t.trials],
                "regulator_comments": [_comment(c) for c in t.comments],
                "built_at": t.built_at,
            })

    @server.tool(annotations=_READ_ONLY)
    def get_trial(
        trial: Annotated[str, Field(description="NCT id or trial name, e.g. NCT02277743, SOLO 1, BOREAS, Trial 5")],
    ) -> str:
        """One trial in full: products, indication, arms, status and sponsor, every endpoint that has numbers (and all
        primary ones) with each arm's values from every source, label, SmPC and publication values not placed on a
        registered endpoint, the label and SmPC sentences that cite the trial, publications, and regulator comments
        on it."""
        with connection() as con:
            v = query.trial(con, trial)
            return _out({
                **_trial(v.trial, with_unplaced=True),
                "status": v.status, "sponsor": v.sponsor, "start_date": v.start_date,
                "completion_date": v.completion_date,
                "products": v.products, "indications": v.indications, "arms": v.arms,
                "cited_by": [{"document": c["document"], "locator": c["locator"], "text": c["text"],
                              "passage_id": c["passage_id"]} for c in v.label_citations],
                "regulator_comments": [_comment(c) for c in v.comments],
                "built_at": v.built_at,
            })

    @server.tool(annotations=_READ_ONLY)
    def compare_trials(
        trials: Annotated[list[str], Field(description="two or more NCT ids or trial names", min_length=2,
                                           max_length=8)],
        include_secondary: Annotated[bool, Field(description="also line up secondary endpoints")] = True,
        limit: Annotated[int, Field(description="most endpoint rows; endpoints shared by the most trials come first",
                                    ge=1, le=100)] = 25,
    ) -> str:
        """Trials side by side, lined up on the conformed endpoint (same measurement, form and timepoint), with each
        trial's registered wording and numbers in each row. Rows shared by the most trials come first."""
        with connection() as con:
            c = query.compare(con, trials, ("primary", "secondary") if include_secondary else ("primary",))
            rows = [{
                "measurement": r["measurement_id"], "form": r["form_id"], "timepoint": r["timepoint"],
                "trials": {nct: [_endpoint(ep, with_conformed=False) for ep in eps] for nct, eps in r["trials"].items()},
            } for r in c.rows[:limit]]
            return _out(_drop_none({"trials": c.trials, "rows": rows,
                                    "rows_not_shown": max(0, len(c.rows) - limit) or None, "built_at": c.built_at}))

    @server.tool(annotations=_READ_ONLY)
    def get_regulatory_comments(
        product: Annotated[str | None, Field(description="INN or brand; all products when left out")] = None,
        measurement: Annotated[str | None, Field(description="only comments on this measurement, e.g. IGA, EASI, "
                                                             "exacerbation")] = None,
        trial: Annotated[str | None, Field(description="only comments on this trial (NCT id or name)")] = None,
        stance: Annotated[Literal["accepted", "concern", "requested_change", "neutral"] | None,
                          Field(description="only this stance")] = None,
        agency: Annotated[Literal["EMA", "FDA"] | None, Field(description="only this agency")] = None,
    ) -> str:
        """What the CHMP (EPARs, variation reports) and the FDA (reviews, where fetched) said about endpoints: each
        comment with its stance, verbatim quote, document, page or section, and URL."""
        with connection() as con:
            ids = query.resolve_measurements(con, measurement) if measurement else None
            tid = query.resolve_trial(con, trial) if trial else None
            rows = query.comments(con, product=product, measurement_ids=ids, stance=stance, agency=agency,
                                  trial_id=tid)
            return _out({"count": len(rows), "comments": [_comment(c) for c in rows]})

    @server.tool(annotations=_READ_ONLY)
    def search_evidence(
        text: Annotated[str, Field(description="a question or words, e.g. 'was the itch NRS validated', "
                                               "'IGA clinically meaningful', 'exacerbation rate relevance'")],
        source: Annotated[Literal["regulator", "label", "registry", "publication", "approval", "guidance"] | None,
                          Field(description="only this kind of document: regulator (EMA assessment reports and FDA "
                                            "reviews, every paragraph), label (FDA label sections, EU SmPC), registry "
                                            "(ClinicalTrials.gov records and results), publication (PubMed abstracts), "
                                            "approval (Drugs@FDA, EMA medicines report), guidance (FDA guidances and "
                                            "EMA guidelines)")] = None,
        product: Annotated[str | None, Field(description="only documents about this product (INN or brand)")] = None,
        mode: Annotated[Literal["auto", "hybrid", "semantic", "keyword"],
                        Field(description="hybrid fuses keyword (BM25) and semantic (embedding) search; keyword "
                                          "suits exact terms and ids, semantic paraphrased questions; auto is hybrid "
                                          "when the database has embeddings")] = "auto",
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> str:
        """Search every passage in the database, best first, by words and by meaning: the EMA assessment reports and
        FDA reviews paragraph by paragraph, FDA label sections, the EU SmPC, registry records and PubMed abstracts.
        Use it for questions the structured tools do not cover, such as what an assessment report said about a
        scale's validation. Each hit has a passage_id to quote and to open with get_passage."""
        with connection() as con:
            hits = query.search(con, text, limit=limit, group=source, product=product, mode=mode)
            return _out(_drop_none({"mode": hits.mode, "note": hits.note, "hits": [_drop_none({
                "passage_id": h.passage_id, "score": h.score, "match": h.match, "source": h.group,
                "document": h.document, "locator": h.locator, "products": h.products,
                "text": _clip(h.text, 600), "url": h.url}) for h in hits]}))

    @server.tool(annotations=_READ_ONLY)
    def find_guidance(
        indication: Annotated[str, Field(description="an indication id or a word of its name: 'copd', 'nsclc', "
                                                     "'atopic'")],
        question: Annotated[str | None, Field(description="what to look for in the guidance, e.g. 'SGRQ responder "
                                                          "threshold', 'ORR in a single-arm trial', 'exacerbation "
                                                          "definition'")] = None,
        limit: Annotated[int, Field(ge=1, le=20)] = 8,
    ) -> str:
        """The FDA guidances and EMA guidelines that apply to an indication: the indication's own, its therapeutic
        area's (oncology) and the statistics guidance every trial follows (estimands, multiple endpoints), each with
        its agency, status (final or draft), date, reference and what it settles. With a question, the guidance
        paragraphs that answer it best, each with a passage_id to quote. Guidance is what an agency recommends, not a
        precedent: say which document and whether it is a draft."""
        with connection() as con:
            g = query.guidance(con, indication, question, limit=limit)
            for d in g["documents"]:
                d.pop("passage_id", None)
            for p in g.get("passages", []):
                p["text"] = _clip(p["text"], 800)
            return _out(_drop_none(g))

    @server.tool(annotations=_READ_ONLY)
    def get_passage(
        passage_id: Annotated[str, Field(description="a passage_id from another tool's answer")],
    ) -> str:
        """One passage verbatim (a label or SmPC sentence or table cell, a registry results value, a paragraph of an
        assessment report), with its document, locator, URL and version, and what the database built from it."""
        with connection() as con:
            p = query.passage(con, passage_id)
            p.pop("cache_path", None)
            return _out(_drop_none(p))

    @server.tool(annotations=_READ_ONLY)
    def check_label_against_registry(
        trial: Annotated[str | None, Field(description="only this trial (NCT id or name)")] = None,
        only_differences: Annotated[bool, Field(description="only the values that differ")] = False,
    ) -> str:
        """Every FDA label, EU SmPC and publication (abstract) number placed on a registered endpoint and arm, beside
        ClinicalTrials.gov's number for the same endpoint and arm, and whether they agree (to the printed rounding, or
        within 0.5 points for a percentage). A difference usually means a different analysis population, imputation
        or endpoint definition."""
        with connection() as con:
            tid = query.resolve_trial(con, trial) if trial else None
            rows = [r for r in query.crosscheck(con) if tid is None or r["trial_id"] == tid]
            summary = {src: {"placed": sum(1 for r in rows if r["source"] == src),
                             "agree": sum(1 for r in rows if r["source"] == src and r["agrees"])}
                       for src in ("fda_label", "ema_smpc", "publication")}
            if only_differences:
                rows = [r for r in rows if not r["agrees"]]
            return _out({"summary": summary, "rows": [_drop_none(r) for r in rows]})

    # ---- the endpoint selection workflow (docs/AGENT.md) ------------------

    @server.tool(annotations=_READ_ONLY)
    def resolve_brief(
        indication: Annotated[str, Field(description="the indication as the user wrote it, e.g. 'moderate to "
                                                     "severe atopic dermatitis', 'COPD', 'NSCLC'")],
        drug_class: Annotated[str | None, Field(description="the drug class as written, e.g. 'anti-IL-13 "
                                                            "antibody', 'JAK inhibitor'")] = None,
        endpoint: Annotated[str | None, Field(description="a candidate endpoint in words, e.g. 'IGA of 0 or 1 and "
                                                          "a reduction of at least 2 points'")] = None,
        timepoint: Annotated[str | None, Field(description="its timepoint, e.g. 'week 16'")] = None,
    ) -> str:
        """Step 2 of select_endpoint: the brief's words as this database's terms. The indication; the drug class
        with the products of that class and of its family (parent class) in the indication, and which level
        precedent will come from; the candidate endpoint conformed to measurement, form, responder criterion and
        timepoint, with the variants of the same concept; every product in the indication with its FDA and EMA
        standing; and anything that could not be resolved."""
        with connection() as con:
            return _out(selection.resolve_brief(con, indication, drug_class, endpoint, timepoint))

    @server.tool(annotations=_READ_ONLY)
    def endpoint_landscape(
        indication: Annotated[str, Field(description="atopic_dermatitis, copd, nsclc, or a word of the name")],
        drug_class: Annotated[str | None, Field(description="mark the trials of this class and its family")] = None,
        phase3_only: Annotated[bool, Field(description="only phase 3 trials")] = False,
        limit: Annotated[int, Field(ge=1, le=30, description="most candidate families")] = 8,
    ) -> str:
        """Step 3 of select_endpoint: every efficacy endpoint used as a primary in the indication, grouped into
        families (same concept and form, so IGA and vIGA-AD responders go together) and ranked by how many trials'
        FDA label or EU SmPC report it, then by how often it was primary. Per family: trials, products, timepoints
        and responder criteria with counts, variants, key-secondary use, the class's own trials, regulator comment
        stances with the most pressing quotes, and a passage_id per trial's registered wording."""
        with connection() as con:
            return _out(selection.landscape(con, indication, drug_class, phase3_only=phase3_only, limit=limit))

    @server.tool(annotations=_READ_ONLY)
    def describe_endpoint(
        measurement: Annotated[str, Field(description="measurement id, synonym or word: IGA, vIGA-AD, EASI, "
                                                      "itch NRS, FEV1, exacerbation")],
    ) -> str:
        """Step 5 of select_endpoint: what the knowledge base's vocabulary says about a measurement and every
        variant of the same concept: definition, score range, direction, minimal clinically important difference
        where recorded, notes (validation, how variants differ), synonyms, the trials that used each as primary
        or secondary, and the derivations an endpoint can use (trough, weekly mean, confirmed)."""
        with connection() as con:
            return _out(selection.describe_endpoint(con, measurement))

    @server.tool(annotations=_READ_ONLY)
    def planning_numbers(
        measurement: Annotated[str, Field(description="measurement: IGA, EASI, itch NRS, exacerbation, FEV1, ORR")],
        indication: Annotated[str | None, Field(description="only trials in this indication")] = None,
        form: Annotated[str | None, Field(description="responder_proportion, change_from_baseline, event_rate, "
                                                      "...; needed when trials report several kinds")] = None,
        week: Annotated[str | None, Field(description="only this timepoint in weeks, e.g. 16")] = None,
        criterion: Annotated[str | None, Field(description="only this responder criterion in words, e.g. 'IGA "
                                                           "of 0 or 1 and a reduction of at least 2 points', 'EASI-75'")] = None,
        drug_class: Annotated[str | None, Field(description="also summarise this class's own trials")] = None,
        primary_only: Annotated[bool, Field(description="only primary endpoints")] = False,
        power: Annotated[float, Field(description="power for the sketch: 0.8, 0.85, 0.9 or 0.95")] = 0.9,
    ) -> str:
        """Step 7 of select_endpoint: per trial, the comparator (placebo or control) and each active arm's result
        on the endpoint, from the most precise source (registry, then FDA label, EU SmPC, publication), with n,
        SD where posted, background therapy and passage_ids; then the spread across trials (comparator response,
        active response, best effect, by class) and a sample-size sketch from the medians (two proportions or two
        means; event rates give rate ratios instead). The sketch is a guide for a statistician, not a sample
        size."""
        with connection() as con:
            return _out(selection.planning_numbers(con, measurement, indication, form=form, week=week,
                                                   criterion=criterion, drug_class=drug_class,
                                                   primary_only=primary_only, power=power))

    @server.tool(annotations=_READ_ONLY)
    def check_design(
        endpoint: Annotated[str, Field(description="the draft primary endpoint in words, naming the instrument "
                                                   "and threshold, e.g. 'IGA of 0 or 1 and a reduction of at "
                                                   "least 2 points', 'annualised rate of moderate or severe "
                                                   "exacerbations', 'PFS by BICR per RECIST 1.1'")],
        indication: Annotated[str, Field(description="atopic_dermatitis, copd, nsclc")],
        timepoint: Annotated[str | None, Field(description="the draft timepoint, e.g. 'week 16'")] = None,
        control: Annotated[Literal["placebo", "active"] | None,
                           Field(description="the draft comparator")] = None,
        drug_class: Annotated[str | None, Field(description="mark the trials of this class and its family")] = None,
        primary_only: Annotated[bool, Field(description="compare with primary endpoints only")] = True,
    ) -> str:
        """Step 8 of select_endpoint: a draft endpoint against every precedent trial with the same endpoint family,
        dimension by dimension (instrument variant, timepoint, responder criterion as matches / broader /
        narrower, oncology response criteria and assessor, comparator), with whether the FDA label and EU SmPC
        report each trial's result, its background therapy, and passage_ids for the registered wording and the
        registered design. A difference is precedent the draft departs from, to justify or to follow."""
        with connection() as con:
            return _out(selection.check_design(con, endpoint, indication, timepoint=timepoint, control=control,
                                               drug_class=drug_class, primary_only=primary_only))

    @server.tool(annotations=_READ_ONLY)
    def specify_usdm(
        endpoint: Annotated[str, Field(description="the chosen endpoint in words, naming the instrument, form and "
                                                   "criterion, e.g. 'proportion with IGA of 0 or 1 and a reduction "
                                                   "of at least 2 points from baseline'")],
        indication: Annotated[str, Field(description="atopic_dermatitis, copd, nsclc")],
        timepoint: Annotated[str | None, Field(description="e.g. 'Week 16', 'over 52 weeks'")] = None,
        level: Annotated[Literal["primary", "secondary", "exploratory"], Field(description="endpoint level")]
        = "primary",
        population: Annotated[str | None, Field(description="analysis population; default all randomised "
                                                            "participants")] = None,
        treatment: Annotated[str | None, Field(description="the treatment the estimand is about, e.g. 'Drug X "
                                                           "300 mg every 2 weeks'")] = None,
        comparator: Annotated[str | None, Field(description="e.g. 'placebo', 'dupilumab 300 mg every 2 weeks'")]
        = None,
        intercurrent_events: Annotated[list[IntercurrentEvent] | None,
                                       Field(description="each event with its ICH E9(R1) strategy")] = None,
        summary_measure: Annotated[str | None, Field(description="population-level summary; default from the "
                                                                 "endpoint's form")] = None,
    ) -> str:
        """Step 9 of select_endpoint: the chosen endpoint as CDISC USDM 4.0, an Objective holding the Endpoint (its
        text a syntax template whose dictionary ties each tag to the knowledge base's vocabulary) and an Estimand
        (population, variable, intercurrent events with strategies, summary measure). `derived` lists what was
        filled in by default and `open` what the team still has to decide; say both."""
        with connection() as con:
            events = [e.model_dump() for e in intercurrent_events or []]
            return _out(usdm.specify(con, endpoint, indication, timepoint=timepoint, level=level,
                                     population=population, treatment=treatment, comparator=comparator,
                                     intercurrent_events=events, summary_measure=summary_measure))

    @server.prompt(name="select_endpoint", title="Select and specify a primary endpoint",
                   description="From an indication and a drug class (and perhaps a candidate endpoint) to a "
                               "recommended, specified and cited primary endpoint, with its precedent, risks and "
                               "planning numbers.")
    def select_endpoint(indication: str, drug_class: str = "", question: str = "") -> list[dict]:
        return [{"role": "user", "content": workflow.WORKFLOW + "\n\n---\n\n"
                 + workflow.brief(indication, drug_class or None, question or None)}]

    return server


# ---- compact answers ------------------------------------------------------

def _out(obj) -> str:
    """Compact JSON (no indentation): a tool answer is read by a model, and
    whitespace is tokens."""
    return json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":"))


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None and v != [] and v != {}}


def _clip(s: str | None, n: int) -> str | None:
    if s is None:
        return None
    return s if len(s) <= n else s[: n - 1] + "…"


def _value(v: query.Value) -> str:
    """One arm's number as a line: "Dupilumab 300 mg q2w: 38.7 percentage of
    participants (n=106) · ctgov · passage 0ba566e20cc5bc87". Lines, not
    objects, keep a trial with twenty endpoints to a few thousand tokens."""
    unit = (v.unit or "").lower()
    if "participant" in unit and not any(w in unit for w in ("percent", "per ", "rate", "year")) and v.n:
        try:  # a registry count of responders, shown as the label shows it
            shown = f"{v.value}/{v.n} ({float(v.value) * 100 / v.n:.1f}%)"
        except ValueError:
            shown = f"{v.value} {v.unit}"
    else:
        shown = v.value + (f" {v.unit}" if v.unit and v.unit not in v.value else "")
        shown += f" (n={v.n})" if v.n else ""
    # Only a weak placement is worth a word: the label named no week.
    weak = " · placed without a week named" if v.link_method and "no week" in v.link_method else ""
    what = " · ".join(x for x in (v.statistic, v.population, v.analysis) if x)
    return f"{v.arm or '?'}: {shown}{f' [{what}]' if what else ''} · {v.source}{weak} · passage {v.passage_id}"


def _effect(x: query.Effect) -> str:
    """A comparison as a line: "Pembrolizumab vs SOC Chemotherapy: hazard
    ratio 0.50 (0.37, 0.68); p <0.001 [all randomised · interim] · fda_label
    · passage 9d6e…"."""
    what = " · ".join(a for a in (x.population, x.analysis) if a)
    vs = " vs ".join(a for a in (x.experimental, x.control) if a) or "?"
    return (f"{vs}: {x.measure.replace('_', ' ')} {x.shown()}{f' [{what}]' if what else ''} · {x.source}"
            f" · passage {x.passage_id}")


def _timepoint(tp) -> str | None:
    tp = json.loads(tp) if isinstance(tp, str) else tp
    if isinstance(tp, dict) and tp.get("value"):
        return f"{tp.get('unit')} {tp.get('value')}"
    return None


def _endpoint(ep: query.EndpointPrecedent, with_conformed: bool = True) -> dict:
    c = ep.conformed
    out = {"level": ep.level, "registered_text": ep.registered_text, "time_frame": ep.time_frame}
    if with_conformed:
        out.update(measurement=c.get("measurement_id"), form=c.get("form_id"), direction=c.get("direction_id"),
                   timepoint=_timepoint(c.get("timepoint")), criterion=query.criterion_text(c) or None,
                   named_endpoint=c.get("named_endpoint_id"), response_criteria=c.get("response_criteria"),
                   assessor=c.get("assessor"))
        if c.get("conform_status") == "review":
            out["conform_note"] = c.get("review_reason") or "not fully conformed to the vocabulary"
    out["values"] = [_value(v) for v in ep.values]
    if ep.effects:
        out["comparisons"] = [_effect(x) for x in ep.effects]
    return _drop_none(out)


def _trial(tr: query.TrialTrace, with_unplaced: bool = False, publications: int = 8) -> dict:
    out = {"trial": tr.acronym or tr.nct_id, "nct_id": tr.nct_id, "title": tr.title, "phases": tr.phases,
           "enrollment": tr.enrollment, "has_registry_results": tr.has_results,
           "label_citation": tr.label_citation,
           "endpoints": [_endpoint(ep) for ep in tr.endpoints],
           "publications": [_drop_none({"pmid": p["pmid"], "title": p["title"], "journal": p["journal"],
                                        "date": p["pub_date"],
                                        "results_paper": p["registry_type"] == "RESULT" or None,
                                        "read_for_results": p.get("reports_results") or None})
                            for p in tr.publications[:publications]]}
    if len(tr.publications) > publications:
        out["publications_not_shown"] = len(tr.publications) - publications
    if with_unplaced and tr.unplaced_label_values:
        out["values_not_on_a_registered_endpoint"] = [
            f"{_value(v)} · row: {_clip(v.quote, 160)}" for v in tr.unplaced_label_values[:40]]
        if len(tr.unplaced_label_values) > 40:
            out["values_not_shown"] = len(tr.unplaced_label_values) - 40
    if with_unplaced and tr.unplaced_effects:
        out["comparisons_not_on_a_registered_endpoint"] = [_effect(x) for x in tr.unplaced_effects[:20]]
    return _drop_none(out)


def _comment(c: query.CommentRow) -> dict:
    return _drop_none({"product": c.product, "agency": c.agency, "stance": c.stance, "document": c.document,
                       "locator": c.locator, "url": c.url, "trial": c.trial, "measurement": c.measurement_id,
                       "named_endpoint": c.named_endpoint_id,
                       "point": c.point if c.point != c.quote else None, "quote": _clip(c.quote, 500),
                       "method": c.method if c.method != "rules" else None, "passage_id": c.passage_id})


def _precedent(p: query.Precedent, limit: int) -> dict:
    rows = sorted(p.rows, key=lambda r: r.level != "primary")[:limit]
    keep = {id(r) for r in rows}
    indications: dict[str, dict] = {}
    for r in p.rows:  # in the query's order: indication, product, trial
        if id(r) not in keep:
            continue
        ind = indications.setdefault(r.indication, {"indication": r.indication, "products": {}})
        prod = ind["products"].setdefault(r.product, {**_drop_none({
            "product": r.product, "inn": r.inn, "drug_class": r.drug_class_id,
            "fda": r.fda or "not approved for this indication",
            "ema": r.ema or "not authorised for this indication",
            "development": r.development}), "trials": {}})
        trial = prod["trials"].setdefault(r.nct_id, {**_drop_none({"trial": r.acronym or r.nct_id, "nct_id": r.nct_id,
                                                                   "phases": r.phases, "facets": r.facets}),
                                                     "endpoints": []})
        trial["endpoints"].append(_drop_none({
            "level": r.level, "registered_text": r.registered_text, "measurement": r.measurement_id,
            "form": r.form_id, "direction": r.direction_id, "timepoint": r.timepoint,
            "criterion": query.criterion_text({"threshold_components": r.threshold_components}) or None,
            "values": [_value(v) for v in r.values], "comparisons": [_effect(x) for x in r.effects]}))
    out = {"query": p.query, "measurements": p.measurements, "named_endpoints": p.named_endpoints,
           "facets": p.facets, "built_at": p.built_at,
           "indications": [{"indication": i["indication"],
                            "products": [{**pr, "trials": list(pr["trials"].values())}
                                         for pr in i["products"].values()]}
                           for i in indications.values()],
           "regulator_comments": [_comment(c) for c in p.comments]}
    if len(p.rows) > limit:
        out["endpoints_not_shown"] = len(p.rows) - limit
        out["note"] = "narrow with indication, primary_only, form or week, or raise limit"
    if not p.rows:
        out["note"] = "no registered endpoint in this database uses this measurement"
    return _drop_none(out)


def run(db_path: Path | str) -> None:
    create_server(db_path).run("stdio")
