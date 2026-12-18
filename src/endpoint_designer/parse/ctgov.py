"""Read one ClinicalTrials.gov API v2 study record into trial, arms,
registered endpoints, posted results and references."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Outcome:
    level: str  # primary | secondary | other
    measure: str
    description: str | None
    time_frame: str | None
    locator: str


@dataclass(frozen=True)
class ResultValue:
    outcome_index: int
    outcome_type: str  # PRIMARY | SECONDARY | OTHER_PRE_SPECIFIED | POST_HOC
    title: str
    time_frame: str | None
    param_type: str | None  # COUNT_OF_PARTICIPANTS, NUMBER, LEAST_SQUARES_MEAN...
    unit: str | None
    group_id: str
    group_title: str
    group_description: str | None
    n: int | None
    value_text: str
    value_num: float | None
    lower: float | None
    upper: float | None
    category: str | None
    locator: str
    spread: float | None = None  # a standard deviation or error, where `dispersion` says which
    dispersion: str | None = None  # dispersionType: "Standard Deviation", "95% Confidence Interval"


@dataclass(frozen=True)
class ArmGroup:
    """A registered arm (armsInterventionsModule.armGroups): its type says
    what the arm is for, which posted result groups do not."""

    label: str
    type: str | None  # EXPERIMENTAL | PLACEBO_COMPARATOR | ACTIVE_COMPARATOR | NO_INTERVENTION | SHAM_COMPARATOR | OTHER
    description: str | None
    interventions: tuple[str, ...]


@dataclass(frozen=True)
class OutcomeAnalysis:
    """A posted statistical analysis comparing groups: the hazard ratio of an
    oncology trial, a difference in proportions."""

    outcome_index: int
    title: str
    group_ids: tuple[str, ...]
    group_titles: tuple[str, ...]
    param_type: str | None  # "Hazard Ratio (HR)", "Difference in percentages"
    value_text: str
    value_num: float | None
    ci_pct: float | None
    lower: float | None
    upper: float | None
    p_value: str | None
    method: str | None  # "Regression, Cox"
    comment: str | None  # statisticalComment, e.g. what it was stratified by
    locator: str


@dataclass(frozen=True)
class OutcomeMeta:
    """What a posted outcome measure says about itself."""

    population: str | None  # populationDescription
    dispersion: str | None  # "95% Confidence Interval", "Full Range"
    description: str | None


@dataclass
class Study:
    nct_id: str
    acronym: str | None
    brief_title: str
    official_title: str | None
    phases: list[str]
    status: str | None
    enrollment: int | None
    sponsor: str | None
    start_date: str | None
    completion_date: str | None
    has_results: bool
    conditions: list[str]
    outcomes: list[Outcome] = field(default_factory=list)
    results: list[ResultValue] = field(default_factory=list)
    references: list[tuple[str, str, str]] = field(default_factory=list)  # (pmid, type, citation)
    last_update: str | None = None
    interventions: list[tuple[str, list[str]]] = field(default_factory=list)  # (name, other names)
    max_age_years: float | None = None  # eligibilityModule.maximumAge; None when there is no upper limit
    org_study_id: str | None = None  # the sponsor's id, e.g. "R668-AD-1526"
    secondary_ids: list[str] = field(default_factory=list)  # e.g. "COMPARE", EudraCT numbers
    analyses: list[OutcomeAnalysis] = field(default_factory=list)
    outcome_meta: dict[int, OutcomeMeta] = field(default_factory=dict)  # outcome_index -> meta
    allocation: str | None = None  # designModule.designInfo: RANDOMIZED | NON_RANDOMIZED | NA
    intervention_model: str | None = None  # PARALLEL | CROSSOVER | SINGLE_GROUP | ...
    masking: str | None = None  # NONE | SINGLE | DOUBLE | TRIPLE | QUADRUPLE
    arm_groups: list[ArmGroup] = field(default_factory=list)


def _get(obj, *path, default=None):
    for p in path:
        if not isinstance(obj, dict) or p not in obj:
            return default
        obj = obj[p]
    return obj


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _years(age: str | None) -> float | None:
    """"17 Years" -> 17.0, "6 Months" -> 0.5."""
    if not age:
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(year|month|week|day)", age, re.I)
    if not m:
        return None
    per_year = {"year": 1, "month": 12, "week": 52, "day": 365}[m.group(2).lower()]
    return float(m.group(1)) / per_year


def parse_study(doc: dict) -> Study:
    ps = doc.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    nct = ident["nctId"]
    st = Study(
        nct_id=nct,
        acronym=ident.get("acronym"),
        brief_title=ident.get("briefTitle", ""),
        official_title=ident.get("officialTitle"),
        phases=_get(ps, "designModule", "phases", default=[]) or [],
        status=_get(ps, "statusModule", "overallStatus"),
        enrollment=_get(ps, "designModule", "enrollmentInfo", "count"),
        sponsor=_get(ps, "sponsorCollaboratorsModule", "leadSponsor", "name"),
        start_date=_get(ps, "statusModule", "startDateStruct", "date"),
        completion_date=_get(ps, "statusModule", "primaryCompletionDateStruct", "date"),
        has_results=bool(doc.get("hasResults")),
        conditions=_get(ps, "conditionsModule", "conditions", default=[]) or [],
        last_update=_get(ps, "statusModule", "lastUpdatePostDateStruct", "date"),
    )
    om = ps.get("outcomesModule", {})
    for key, level in (("primaryOutcomes", "primary"), ("secondaryOutcomes", "secondary"), ("otherOutcomes", "other")):
        for i, o in enumerate(om.get(key, []) or []):
            st.outcomes.append(
                Outcome(level, o.get("measure", ""), o.get("description"), o.get("timeFrame"),
                        f"protocolSection.outcomesModule.{key}[{i}]")
            )
    st.max_age_years = _years(_get(ps, "eligibilityModule", "maximumAge"))
    st.org_study_id = _get(ident, "orgStudyIdInfo", "id")
    st.secondary_ids = [s["id"] for s in ident.get("secondaryIdInfos", []) or [] if s.get("id")]
    design = _get(ps, "designModule", "designInfo", default={}) or {}
    st.allocation = design.get("allocation")
    st.intervention_model = design.get("interventionModel")
    st.masking = _get(design, "maskingInfo", "masking")
    for ag in _get(ps, "armsInterventionsModule", "armGroups", default=[]) or []:
        st.arm_groups.append(ArmGroup(ag.get("label", ""), ag.get("type"), ag.get("description"),
                                      tuple(ag.get("interventionNames") or ())))
    for iv in _get(ps, "armsInterventionsModule", "interventions", default=[]) or []:
        st.interventions.append((iv.get("name", ""), list(iv.get("otherNames") or [])))
    for r in _get(ps, "referencesModule", "references", default=[]) or []:
        if r.get("pmid"):
            st.references.append((str(r["pmid"]), r.get("type", ""), r.get("citation", "")))

    measures = _get(doc, "resultsSection", "outcomeMeasuresModule", "outcomeMeasures", default=[]) or []
    for oi, m in enumerate(measures):
        groups = {g["id"]: g for g in m.get("groups", [])}
        st.outcome_meta[oi] = OutcomeMeta(m.get("populationDescription"), m.get("dispersionType"),
                                          m.get("description"))
        for ai, a in enumerate(m.get("analyses", []) or []):
            gids = tuple(a.get("groupIds") or ())
            st.analyses.append(OutcomeAnalysis(
                outcome_index=oi, title=m.get("title", ""), group_ids=gids,
                group_titles=tuple(groups.get(g, {}).get("title", g) for g in gids),
                param_type=a.get("paramType"), value_text=str(a.get("paramValue", "")),
                value_num=_num(a.get("paramValue")), ci_pct=_num(a.get("ciPctValue")),
                lower=_num(a.get("ciLowerLimit")), upper=_num(a.get("ciUpperLimit")),
                p_value=a.get("pValue"), method=a.get("statisticalMethod"),
                comment=a.get("statisticalComment"),
                locator=f"resultsSection.outcomeMeasuresModule.outcomeMeasures[{oi}].analyses[{ai}]"))
        denoms = {}
        for d in m.get("denoms", []) or []:
            if (d.get("units") or "").lower() in ("participants", ""):
                for c in d.get("counts", []):
                    denoms[c["groupId"]] = int(c["value"]) if str(c.get("value", "")).isdigit() else None
        for ci, cls in enumerate(m.get("classes", []) or []):
            for ki, cat in enumerate(cls.get("categories", []) or []):
                for mi, meas in enumerate(cat.get("measurements", []) or []):
                    gid = meas.get("groupId")
                    g = groups.get(gid, {})
                    value = meas.get("value", "")
                    st.results.append(
                        ResultValue(
                            outcome_index=oi,
                            outcome_type=m.get("type", ""),
                            title=m.get("title", ""),
                            time_frame=m.get("timeFrame"),
                            param_type=m.get("paramType"),
                            unit=m.get("unitOfMeasure"),
                            group_id=gid,
                            group_title=g.get("title", gid or ""),
                            group_description=g.get("description"),
                            n=denoms.get(gid),
                            value_text=str(value),
                            value_num=_num(value),
                            lower=_num(meas.get("lowerLimit")),
                            upper=_num(meas.get("upperLimit")),
                            category=cat.get("title") or cls.get("title"),
                            locator=(f"resultsSection.outcomeMeasuresModule.outcomeMeasures[{oi}]"
                                     f".classes[{ci}].categories[{ki}].measurements[{mi}]"),
                            spread=_num(meas.get("spread")),
                            dispersion=m.get("dispersionType"),
                        )
                    )
    return st
