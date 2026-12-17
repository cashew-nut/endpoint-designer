"""Endpoint conformance, delegated to the knowledge base's engine.

The vocabulary is loaded from the installed `clinical-endpoints` package into
`vocab.*` tables of the graph database, so a graph and the vocabulary it was
conformed against travel together.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import duckdb
from clinical_endpoints.conform.pipeline import ConformedEndpoint, conform_row
from clinical_endpoints.conform.rules import load_rules
from clinical_endpoints.vocab.loader import default_vocab_dir, load_vocab, write_vocab_tables

_DIMENSIONS = (
    "measurement_id", "form_id", "reference_id", "direction_id", "scale_id",
    "threshold_comparator", "threshold_value", "threshold_unit", "threshold_components", "timepoint_extracted",
)


class Conformer:
    def __init__(self, con: duckdb.DuckDBPyConnection):
        vocab_dir = default_vocab_dir()
        write_vocab_tables(con, load_vocab(vocab_dir), vocab_dir=vocab_dir)
        self.rules = load_rules(con)
        self._memo: dict[tuple, object] = {}

    def conform(self, nct, level, measure, description, time_frame, ta_id):
        key = (nct, level, measure, description, time_frame, ta_id)
        if key not in self._memo:
            row = dict(nct_id=nct, outcome_type=level, measure=measure, description=description,
                       time_frame=time_frame, population=None)
            self._memo[key] = conform_row(self.rules, row, ta_id=ta_id)
        return self._memo[key]

    def endpoint(self, g, nct, level, measure, description, time_frame, ta_id) -> str:
        """Conform one registered outcome and add its endpoint node; returns endpoint_id."""
        res = self.conform(nct, level, measure, description, time_frame, ta_id)
        if isinstance(res, ConformedEndpoint):
            dims = {d: getattr(res, d) for d in _DIMENSIONS}
            # Oncology endpoints are told apart by name (PFS and DoR share a
            # measurement and a form), so the named endpoint joins the
            # identity when there is one; an endpoint without one keeps the
            # id it always had.
            if res.named_endpoint_id:
                dims["named_endpoint_id"] = res.named_endpoint_id
            # Likewise the oncology qualifiers: PFS by BICR and PFS by the
            # investigator are two nodes, each carrying its own. Outside
            # oncology they are dropped: an EASI that one registry record calls
            # "investigator-assessed" is the same endpoint as one that doesn't.
            qualifiers = {q: getattr(res, q, None) for q in ("response_criteria_id", "assessor_id")
                          if ta_id == "oncology" and getattr(res, q, None)}
            dims.update(qualifiers)
            eid = hashlib.md5(json.dumps(dims, sort_keys=True, default=str).encode()).hexdigest()[:16]
            g.add("endpoint", eid, endpoint_id=eid, conform_status="conformed",
                  measurement_id=res.measurement_id, form_id=res.form_id, reference_id=res.reference_id,
                  direction_id=res.direction_id, scale_id=res.scale_id,
                  threshold_comparator=res.threshold_comparator, threshold_value=res.threshold_value,
                  threshold_unit=res.threshold_unit, threshold_components=res.threshold_components,
                  timepoint=res.timepoint_extracted, review_reason=None,
                  named_endpoint_id=res.named_endpoint_id, event_id=res.event_id,
                  response_criteria=qualifiers.get("response_criteria_id"),
                  assessor=qualifiers.get("assessor_id"))
            return eid
        d = dataclasses.asdict(res)
        eid = hashlib.md5(f"review\x1f{measure}\x1f{time_frame}".encode()).hexdigest()[:16]
        g.add("endpoint", eid, endpoint_id=eid, conform_status="review", measurement_id=None,
              form_id=d.get("candidate_form_id"), reference_id=None, direction_id=d.get("candidate_direction_id"),
              scale_id=None, threshold_comparator=None, threshold_value=None, threshold_unit=None,
              threshold_components=None, timepoint=None, review_reason=d.get("reason"))
        return eid
