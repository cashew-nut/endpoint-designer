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
    kind           VARCHAR NOT NULL,  -- approval | efficacy_supplement | marketing_authorisation
    submission     VARCHAR,
    status         VARCHAR,
    action_date    VARCHAR,
    population     VARCHAR
);

CREATE TABLE graph.indication (
    indication_id VARCHAR PRIMARY KEY,
    label         VARCHAR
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
    has_results     BOOLEAN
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
    review_reason        VARCHAR
);

CREATE TABLE graph.trial_endpoint (
    trial_endpoint_id VARCHAR PRIMARY KEY,
    trial_id          VARCHAR NOT NULL,
    endpoint_id       VARCHAR NOT NULL,
    level             VARCHAR NOT NULL,      -- primary | secondary | other
    registered_text   VARCHAR NOT NULL,
    description       VARCHAR,
    time_frame        VARCHAR,
    passage_id        VARCHAR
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
    model          VARCHAR NOT NULL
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
    link_confidence   DOUBLE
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
