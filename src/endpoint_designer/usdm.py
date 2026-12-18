"""The chosen endpoint as CDISC USDM 4.0: objective, endpoint and estimand.

The last step of the selection workflow (docs/AGENT.md) hands the team a
specification. This puts it in the form a study builder takes: the draft
endpoint is conformed with the knowledge base's engine, and its Endpoint, with
the syntax template and dictionary that tie each tag back to the vocabulary,
comes from the knowledge base's own USDM projection, so a designed endpoint
and a registered one read the same way.

The estimand (ICH E9(R1)) is mostly the team's decision. What the caller
gives (population, treatment, comparator, intercurrent events and their
strategies) is used as given; what is filled in by default (the summary
measure from the endpoint's form, the objective's wording) is listed under
`derived`, and what nobody gave is listed under `open`, so nothing synthesised
passes for a decision.
"""
from __future__ import annotations

import json
from dataclasses import fields

from . import query

STRATEGIES = ("treatment_policy", "composite", "hypothetical", "while_on_treatment", "principal_stratum")
_STRATEGY_TEXT = {
    "treatment_policy": "Treatment policy: the event is disregarded and values after it are used as observed.",
    "composite": "Composite: the event is part of the variable (for a responder endpoint, the participant counts as "
                 "a non-responder).",
    "hypothetical": "Hypothetical: the value is that which would have been observed had the event not occurred.",
    "while_on_treatment": "While on treatment: values up to the event are used.",
    "principal_stratum": "Principal stratum: the effect in the participants in whom the event would not occur.",
}
# Population-level summary by the endpoint's form, when the caller names none.
_SUMMARY_BY_FORM = {
    "responder_proportion": "Difference in proportions of responders (treatment minus comparator)",
    "change_from_baseline": "Difference in mean change from baseline (treatment minus comparator)",
    "percent_change_from_baseline": "Difference in mean percent change from baseline (treatment minus comparator)",
    "event_rate": "Ratio of event rates (treatment over comparator)",
    "time_to_event": "Hazard ratio (treatment over comparator)",
    "event_count": "Ratio of event rates (treatment over comparator)",
}
LEVELS = ("primary", "secondary", "exploratory")


def specify(con, endpoint: str, indication: str, *, timepoint: str | None = None, level: str = "primary",
            population: str | None = None, treatment: str | None = None, comparator: str | None = None,
            intercurrent_events: list[dict] | None = None, summary_measure: str | None = None) -> dict:
    """USDM 4.0 Objective, Endpoint (with its SyntaxTemplateDictionary) and Estimand for a draft endpoint.

    `intercurrent_events` is a list of {"event": ..., "strategy": one of STRATEGIES, "rationale": optional}."""
    from clinical_endpoints.conform.pipeline import ConformedEndpoint, conform_row
    from clinical_endpoints.conform.rules import load_rules
    from clinical_endpoints.usdm import codes
    from clinical_endpoints.usdm.ids import IdFactory
    from clinical_endpoints.usdm.project import (
        SourceRow,
        _build_endpoint,
        _concept_list,
        _endpoint_concept,
        _humanise,
        _SharedInstances,
        load_projection_rules,
    )
    from clinical_endpoints.usdm.templates import parse_template, render

    from .selection import resolve_indication

    if level not in LEVELS:
        raise query.NotFound(f"level must be one of {', '.join(LEVELS)}")
    events = intercurrent_events or []
    for e in events:
        if e.get("strategy") not in STRATEGIES:
            raise query.NotFound(f"intercurrent event {e.get('event')!r}: strategy must be one of "
                                 f"{', '.join(STRATEGIES)}")
    ind = resolve_indication(con, indication)
    ta = con.execute("SELECT CASE WHEN ncit_code IS NOT NULL THEN 'oncology' END FROM graph.indication "
                     "WHERE indication_id = ?", [ind]).fetchone()
    res = conform_row(load_rules(con), dict(nct_id="draft", outcome_type=level, measure=endpoint, description=None,
                                            time_frame=timepoint, population=population),
                      ta_id=ta[0] if ta else None)
    if not isinstance(res, ConformedEndpoint):
        raise query.NotFound(f"the knowledge base could not read {endpoint!r} as an endpoint "
                             f"({getattr(res, 'reason', 'no match')}); name the instrument, the form (responder, "
                             "change from baseline, rate, time to event) and the criterion")
    names = {f.name for f in fields(SourceRow)}
    row = SourceRow(**{k: v for k, v in vars(res).items() if k in names}, conformed=True)

    rules = load_projection_rules(con)
    ids = IdFactory()
    shared = _SharedInstances(ids, rules)
    ep, dictionary, tier, _defaulted = _build_endpoint(row, rules, ids, shared, 1)

    derived = ["Endpoint.purpose (from the measurement's domain)"]
    open_: list[str] = []
    comps = json.loads(res.threshold_components) if getattr(res, "threshold_components", None) else []
    notes: list[str] = []
    if len(comps) > 1:
        # The knowledge base's templates carry one threshold tag: a compound criterion (IGA 0 or 1 AND a 2-point
        # improvement) renders with its first part only. The full criterion rides along, and the tier says so.
        from .selection import criterion_signature

        crit = " and ".join(c["text"] for c in comps)
        ep["extensionAttributes"].append(_ext(ids, "tag:criterion", crit))
        notes.append(f"Endpoint.text names one threshold; the full responder criterion is: {crit} "
                     f"({criterion_signature(comps)}). Endpoint.description keeps the draft's own words.")
        tier = "partial" if tier == "templated" else tier

    concept = _concept_list([_humanise(_endpoint_concept(row, rules))], rules.concept_list_limit)
    template = rules.objective_templates.get(level, "")
    obj_label = (render(parse_template(template), {"concept_list": concept}).label if concept and template
                 else rules.objective_templates.get("_unresolved", ""))
    derived.append("Objective text (from the knowledge base's objective template)")
    objective = {
        "id": ids.mint("Objective"), "extensionAttributes": [], "name": "OBJ1", "label": obj_label,
        "description": "", "text": f"<p>{obj_label}</p>", "dictionaryId": None, "notes": [],
        "level": _code(ids, *codes.OBJECTIVE_LEVEL_CODES[level]) if hasattr(codes, "OBJECTIVE_LEVEL_CODES")
        else ep["level"],
        "endpoints": [ep], "instanceType": "Objective",
    }

    if population:
        pop = shared.population(population)
    else:
        pop = shared.population("All randomised participants (intention to treat)")
        derived.append("AnalysisPopulation (all randomised participants, the usual primary analysis set)")
    if not summary_measure:
        summary_measure = _SUMMARY_BY_FORM.get(row.form_id or "")
        if summary_measure:
            derived.append(f"Estimand.populationSummary (from the form {row.form_id})")
        else:
            open_.append("the population-level summary measure")
    if not events:
        open_.append("intercurrent events and their strategies (rescue medication, treatment discontinuation, "
                     "death where relevant)")
    if not treatment:
        open_.append("the treatment and comparator the estimand compares")
    extensions = [_ext(ids, "tag:treatment", treatment), _ext(ids, "tag:comparator", comparator)]
    estimand = {
        "id": ids.mint("Estimand"),
        "extensionAttributes": [x for x in extensions if x],
        "name": "EST1",
        "label": f"{level.title()} estimand",
        "description": _estimand_sentence(ep["label"], treatment, comparator, pop["label"], summary_measure,
                                          events),
        "populationSummary": summary_measure or "",
        "analysisPopulationId": pop["id"],
        "variableOfInterestId": ep["id"],
        "interventionIds": [],  # no StudyIntervention instances here: treatment and comparator ride as extensions
        "intercurrentEvents": [{
            "id": ids.mint("IntercurrentEvent"), "extensionAttributes": [], "name": f"ICE{i}",
            "label": e["event"], "description": e.get("rationale") or "",
            "text": f"<p>{e['event']}</p>", "dictionaryId": None,
            "strategy": _STRATEGY_TEXT[e["strategy"]], "notes": [], "instanceType": "IntercurrentEvent",
        } for i, e in enumerate(events, 1)],
        "notes": [],
        "instanceType": "Estimand",
    }
    return {
        "endpoint_text": ep["label"],
        "tier": tier,
        "conformed": {"measurement_id": row.measurement_id, "form_id": row.form_id,
                      "reference_id": row.reference_id, "timepoint": json.loads(row.timepoint_extracted)
                      if row.timepoint_extracted else None},
        "usdm_version": codes.USDM_VERSION,
        "objective": objective,
        "estimand": estimand,
        "syntaxTemplateDictionaries": [dictionary] if dictionary else [],
        "biomedicalConceptSurrogates": list(shared.surrogates.values()),
        "analysisPopulations": list(shared.populations.values()),
        "derived": derived,
        "open": open_,
        "notes": notes,
    }


def _code(ids, code: str, decode: str) -> dict:
    from clinical_endpoints.usdm.project import _code as kb_code

    return kb_code(ids, code, decode)


def _ext(ids, url: str, value: str | None) -> dict | None:
    if not value:
        return None
    from clinical_endpoints.usdm.project import _extension

    return _extension(ids, url, valueString=value)


def _estimand_sentence(variable: str, treatment, comparator, population: str, summary, events) -> str:
    """The estimand's five attributes as one sentence (ICH E9(R1))."""
    parts = [f"The effect of {treatment or '[treatment]'} versus {comparator or '[comparator]'} on "
             f"{variable[0].lower() + variable[1:]}",
             f"in {population[0].lower() + population[1:]}"]
    if events:
        parts.append("with " + "; ".join(f"{e['event']} handled by a {e['strategy'].replace('_', ' ')} strategy"
                                         for e in events))
    if summary:
        parts.append(f"summarised as the {summary[0].lower() + summary[1:]}")
    return ", ".join(parts) + "."
