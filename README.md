# endpoint-designer

Regulatory precedent for clinical endpoints, as a local knowledge graph.

Pick an indication and a candidate endpoint; get back the trials that used it,
what they reported, whether the FDA or EMA accepted it (and cited it in the
label or SmPC), what the regulator said about it, and the quoted source for
every fact. Built ahead of time from ClinicalTrials.gov, openFDA, DailyMed,
EMA and PubMed into one DuckDB file; nothing is crawled at question time.

Endpoints are conformed with the vocabulary and engine from
[clinical-study-endpoint-knowledge-base](https://github.com/cashew-nut/clinical-study-endpoint-knowledge-base).

**Status:** plan only. See [`docs/PLAN.md`](docs/PLAN.md). The pilot scope is
atopic dermatitis, worked through Dupixent's SOLO 1 and SOLO 2, then COPD.

FDA review packages can't be fetched from a cloud container; on a laptop run
`python3 scripts/fetch_fda_reviews.py` to cache them under `cache/fda/`.
