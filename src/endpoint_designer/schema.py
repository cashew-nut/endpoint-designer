"""The graph, as DuckDB tables in schema `graph`.

Node tables hold entities; `edge` holds every relationship, each pointing at
the `passage` that is its evidence. A passage is either verbatim prose (a
label sentence, an EMA indication sentence) or a cell of a structured source
(a label table cell, a ClinicalTrials.gov results value), addressed by a
locator precise enough to find it again in the cached document.
"""

DDL = """
CREATE SCHEMA IF NOT EXISTS graph;

CREATE TABLE graph.document (
    doc_id         VARCHAR PRIMARY KEY,
    -- fda_label | drugsfda_record | ema_medicines_report | registry_record | publication_record
    -- | publication_abstract | approval_letter | review
    kind           VARCHAR NOT NULL,
    source         VARCHAR NOT NULL,   -- openfda_label | openfda_drugsfda | ema | ctgov | pubmed | accessdata
    title          VARCHAR,
    url            VARCHAR,
    version        VARCHAR,
    effective_date VARCHAR,
    fetched_at     VARCHAR,
    sha256         VARCHAR,
    cache_path     VARCHAR            -- NULL when only the URL is known (not fetched)
);

CREATE TABLE graph.passage (
    passage_id VARCHAR PRIMARY KEY,
    doc_id     VARCHAR NOT NULL,
    kind       VARCHAR NOT NULL,      -- prose | table_cell | structured | chunk (a document's text, for search)
    locator    VARCHAR NOT NULL,
    text       VARCHAR NOT NULL
);

-- Which product a document is about, for search's product filter. Not a fact
-- of the graph (no edge, no evidence): a document is about the product whose
-- sources it was fetched for.
CREATE TABLE graph.document_product (
    doc_id     VARCHAR NOT NULL,
    product_id VARCHAR NOT NULL
);

-- One vector per passage, from the embedding model named in meta
-- (embed_model); the table is created at build time with the model's width.
-- CREATE TABLE graph.embedding (passage_id VARCHAR PRIMARY KEY, vec FLOAT[n])

CREATE TABLE graph.product (
    product_id    VARCHAR PRIMARY KEY,
    name          VARCHAR,
    inn           VARCHAR,
    drug_class_id VARCHAR,
    development   VARCHAR             -- curated: where a product with no label or EU authorisation stands
);

CREATE TABLE graph.application (
    application_id VARCHAR PRIMARY KEY,
    agency         VARCHAR NOT NULL,  -- FDA | EMA
    number         VARCHAR NOT NULL,
    holder         VARCHAR,
    product_id     VARCHAR
);

CREATE TABLE graph.decision (
    decision_id    VARCHAR PRIMARY KEY,
    application_id VARCHAR NOT NULL,
    agency         VARCHAR NOT NULL,
    -- approval | efficacy_supplement | marketing_authorisation | application_withdrawn
    -- oncology adds: accelerated_approval | conversion_to_full | accelerated_approval_withdrawn
    --               | conditional_ma | conditional_renewal | ma_expired
    kind           VARCHAR NOT NULL,
    submission     VARCHAR,
    status         VARCHAR,
    action_date    VARCHAR,
    population     VARCHAR,
    basis          VARCHAR            -- the endpoint(s) an accelerated or conditional approval rests on, as worded
);

-- An indication, or (oncology) a narrower one under it: a tumour type's
-- setting, line of therapy, biomarker and combination partner. A narrower
-- indication has a parent_id; precedent queries can ask at either level.
CREATE TABLE graph.indication (
    indication_id VARCHAR PRIMARY KEY,
    label         VARCHAR,
    parent_id     VARCHAR,
    ncit_code     VARCHAR,            -- NCI Thesaurus code of the tumour type
    setting       VARCHAR,            -- metastatic | locally_advanced | stage_iii | adjuvant | neoadjuvant | perioperative
    line          VARCHAR,            -- first | second_plus
    biomarker     VARCHAR,            -- as the label words it: "PD-L1 TPS >=50%", "KRAS G12C"
    combination   VARCHAR             -- monotherapy, or what it is given with
);

-- Who a trial's endpoint or result is about: the whole trial (is_itt) or a
-- biomarker-defined part of it (KEYNOTE-024 enrolled only PD-L1 TPS >=50%).
CREATE TABLE graph.population (
    population_id      VARCHAR PRIMARY KEY,
    trial_id           VARCHAR NOT NULL,
    label              VARCHAR NOT NULL,
    biomarker_criteria VARCHAR,       -- JSON: [{"biomarker": "PD-L1 TPS", "op": ">=", "value": 50, "unit": "%"}]
    assay              VARCHAR,
    is_itt             BOOLEAN
);

-- A data cut of a trial: oncology results come from interim, primary and
-- final analyses, and a label moves to later ones over time.
CREATE TABLE graph.analysis (
    analysis_id          VARCHAR PRIMARY KEY,
    trial_id             VARCHAR NOT NULL,
    kind                 VARCHAR,     -- interim | primary | final | updated | not_stated
    label                VARCHAR,     -- as the source words it
    data_cutoff          VARCHAR,
    events               INTEGER,
    information_fraction DOUBLE
);

-- A comparison between two arms (hazard ratio, odds ratio, difference in
-- proportions), which `result` (one arm's value) cannot hold.
CREATE TABLE graph.effect (
    effect_id         VARCHAR PRIMARY KEY,
    trial_id          VARCHAR NOT NULL,
    trial_endpoint_id VARCHAR,
    population_id     VARCHAR,
    analysis_id       VARCHAR,
    experimental_arm  VARCHAR,
    control_arm       VARCHAR,
    source            VARCHAR NOT NULL,   -- ctgov | fda_label | ema_smpc | publication
    row_label         VARCHAR,
    measure           VARCHAR NOT NULL,   -- hazard_ratio | odds_ratio | risk_ratio | difference | other
    value             DOUBLE,
    value_text        VARCHAR,
    lower             DOUBLE,
    upper             DOUBLE,
    ci_level          DOUBLE,
    p_value           VARCHAR,            -- as reported: "<0.0001", "0.005"
    stratified        BOOLEAN,
    method            VARCHAR,            -- "stratified Cox proportional hazards", "Miettinen-Nurminen"
    passage_id        VARCHAR NOT NULL
);

-- What an accelerated or conditional approval obliges: an FDA post-marketing
-- requirement or an EMA specific obligation, usually a confirmatory trial.
CREATE TABLE graph.obligation (
    obligation_id        VARCHAR PRIMARY KEY,
    decision_id          VARCHAR NOT NULL,
    agency               VARCHAR NOT NULL,
    reference            VARCHAR,         -- "4071-1"
    description          VARCHAR NOT NULL,
    projected_completion VARCHAR,
    trial_id             VARCHAR,         -- the confirmatory trial, where named
    passage_id           VARCHAR NOT NULL
);

CREATE TABLE graph.trial (
    trial_id        VARCHAR PRIMARY KEY,  -- the NCT id
    acronym         VARCHAR,
    title           VARCHAR,
    phases          VARCHAR,
    status          VARCHAR,
    enrollment      INTEGER,
    sponsor         VARCHAR,
    start_date      VARCHAR,
    completion_date VARCHAR,
    has_results     BOOLEAN,
    -- The registered design (designModule.designInfo, armGroups), for
    -- telling comparable precedent from a different kind of trial.
    allocation         VARCHAR,           -- RANDOMIZED | NON_RANDOMIZED | NA
    intervention_model VARCHAR,           -- PARALLEL | CROSSOVER | SINGLE_GROUP | ...
    masking            VARCHAR,           -- NONE | SINGLE | DOUBLE | TRIPLE | QUADRUPLE
    control            VARCHAR,           -- placebo | active | placebo_and_active | none: from the arms
    background         VARCHAR,           -- JSON: interventions every arm gets besides placebo and test drugs (TCS)
    arm_groups         VARCHAR,           -- JSON: [{"label", "type", "kind", "interventions"}]
    design_passage_id  VARCHAR            -- the registry passage these come from
);

-- Oncology: where a trial sits in the tumour type, for `precedent --biomarker
-- / --line / --setting`. One row per facet value, each with its evidence: the
-- narrower indication of an approval the trial supports or verifies, or a
-- knowledge base term in its registered titles or conditions.
CREATE TABLE graph.trial_facet (
    trial_id   VARCHAR NOT NULL,
    facet      VARCHAR NOT NULL,          -- biomarker | line | setting
    value      VARCHAR NOT NULL,          -- KB id: kras_g12c, second_line, adjuvant
    method     VARCHAR NOT NULL,          -- narrower_indication | registry_title | registry_conditions
    passage_id VARCHAR NOT NULL,
    PRIMARY KEY (trial_id, facet, value)
);

CREATE TABLE graph.arm (
    arm_id   VARCHAR PRIMARY KEY,
    trial_id VARCHAR NOT NULL,
    title    VARCHAR NOT NULL,
    role     VARCHAR                     -- experimental | placebo | difference
);

CREATE TABLE graph.endpoint (
    endpoint_id          VARCHAR PRIMARY KEY,  -- hash of the conformed dimensions
    conform_status       VARCHAR NOT NULL,     -- conformed | review
    measurement_id       VARCHAR,
    form_id              VARCHAR,
    reference_id         VARCHAR,
    direction_id         VARCHAR,
    scale_id             VARCHAR,
    threshold_comparator VARCHAR,
    threshold_value      DOUBLE,
    threshold_unit       VARCHAR,
    threshold_components VARCHAR,              -- JSON: every condition of a compound criterion
    timepoint            VARCHAR,              -- JSON, from the conform engine
    review_reason        VARCHAR,
    named_endpoint_id    VARCHAR,              -- KB named endpoint: pfs | os | dor | efs | dfs | ...
    event_id             VARCHAR,              -- KB event the endpoint counts, for time-to-event endpoints
    response_criteria    VARCHAR,              -- oncology: recist_1_1 | irecist | rano | lugano_2014 | imwg | ...
    assessor             VARCHAR               -- oncology: bicr | investigator
);

CREATE TABLE graph.trial_endpoint (
    trial_endpoint_id VARCHAR PRIMARY KEY,
    trial_id          VARCHAR NOT NULL,
    endpoint_id       VARCHAR NOT NULL,
    level             VARCHAR NOT NULL,      -- primary | secondary | other
    registered_text   VARCHAR NOT NULL,
    description       VARCHAR,
    time_frame        VARCHAR,
    passage_id        VARCHAR,
    population_id     VARCHAR                -- oncology: the population the endpoint is tested in
);

CREATE TABLE graph.comment (
    comment_id     VARCHAR PRIMARY KEY,
    product_id     VARCHAR NOT NULL,
    agency         VARCHAR NOT NULL,      -- EMA | FDA
    doc_id         VARCHAR NOT NULL,
    passage_id     VARCHAR NOT NULL,      -- the whole paragraph the quote is in
    stance         VARCHAR NOT NULL,      -- accepted | concern | requested_change | neutral
    point          VARCHAR NOT NULL,      -- the regulator's point in one sentence (the quote, for rules)
    quote          VARCHAR NOT NULL,      -- verbatim from the passage
    trial_id       VARCHAR,               -- NULL when it covers the programme
    measurement_id VARCHAR,               -- KB vocab id, NULL when no endpoint could be named
    method         VARCHAR NOT NULL,      -- rules | llm_extract
    model          VARCHAR NOT NULL,
    named_endpoint_id VARCHAR             -- oncology: the named endpoint judged (pfs, os, orr), O5
);

CREATE TABLE graph.result (
    result_id         VARCHAR PRIMARY KEY,
    trial_id          VARCHAR,
    trial_endpoint_id VARCHAR,             -- NULL when a label value could not be placed
    arm_id            VARCHAR,
    source            VARCHAR NOT NULL,    -- ctgov | fda_label | ema_smpc | publication (abstract, pre-regulatory)
    row_label         VARCHAR,
    statistic         VARCHAR,
    value_text        VARCHAR,
    value_num         DOUBLE,
    unit              VARCHAR,
    n                 INTEGER,
    lower             DOUBLE,
    upper             DOUBLE,
    passage_id        VARCHAR NOT NULL,
    link_method       VARCHAR,
    link_confidence   DOUBLE,
    spread            DOUBLE,              -- registry: a standard deviation or error, as `dispersion` says
    dispersion        VARCHAR,             -- registry dispersionType: "Standard Deviation", "95% Confidence Interval"
    population_id     VARCHAR,             -- oncology: whose value it is
    analysis_id       VARCHAR,             -- oncology: which data cut
    estimate          VARCHAR,             -- median | km_landmark | proportion | mean | count
    censored          BOOLEAN              -- a censored value, "14.5+"
);

CREATE TABLE graph.publication (
    pmid     VARCHAR PRIMARY KEY,
    title    VARCHAR,
    journal  VARCHAR,
    pub_date VARCHAR,
    doc_id   VARCHAR
);

CREATE TABLE graph.edge (
    src_type   VARCHAR NOT NULL,
    src_id     VARCHAR NOT NULL,
    rel        VARCHAR NOT NULL,
    dst_type   VARCHAR NOT NULL,
    dst_id     VARCHAR NOT NULL,
    passage_id VARCHAR NOT NULL,
    method     VARCHAR NOT NULL,   -- registry_api | structured_parse | label_citation | curated | ...
    confidence DOUBLE NOT NULL,
    attrs      VARCHAR            -- JSON, relationship-specific detail
);

CREATE TABLE graph.meta (
    key   VARCHAR PRIMARY KEY,
    value VARCHAR
);
"""
