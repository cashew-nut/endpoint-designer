# Plan: an endpoint precedent knowledge graph (immunology pilot)

> **Status: M0 to M7 built** (2026-12-16): `designer build`, `trace`,
> `precedent`, `trial`, `compare`, `search`, `passage`, `check`, `comments`,
> `graph`, `mcp`, `eval extract` and `help` over seven atopic dermatitis
> products and four COPD products in one database, plus four products in
> development with per-arm results read from PubMed abstracts. That includes
> the upstream vocabulary fixes below, the EU SmPC tables, and quoted regulator
> comments from the EMA assessment reports (and FDA reviews, where fetched on
> the laptop). The stretch row is still a plan.
> Written 2026-12-16. Every source fact quoted
> below was fetched live on that date from the public APIs named beside it; the
> CLI output further down is illustrative, not the output of code that exists.

## The question this answers

Someone in ClinDev is choosing a primary endpoint for a moderate-to-severe
atopic dermatitis trial. They have a candidate in mind, say *IGA 0/1 with a
≥2-point improvement at week 16*. Before they commit, they want to see:

1. which trials in this indication used that endpoint (or something close),
2. what those trials reported, arm by arm,
3. whether a regulator accepted it: was it the basis of an approval, does the
   FDA label or the EU SmPC cite it, and with which numbers,
4. what the regulator said about it, in the assessment report or review,
5. where each of those facts came from, quoted, so they can paste it into a
   protocol rationale.

The answer comes out of a database that was built beforehand. Nothing is
crawled at question time.

## Decisions

| decision | choice | why |
|---|---|---|
| repository | **build in `endpoint-designer`**, import `clinical-endpoints` as a library | see [Repository](#repository) |
| first scope | **atopic dermatitis**, then **COPD**: ~13 products and their pivotal trials | dense, recent, both agencies, and clean FDA/EMA disagreements (baricitinib in AD; mepolizumab and ensifentrine in COPD) |
| models | build-time only, **provider-configurable** (Anthropic, Luke's gateway, or local on the MacBook) | same pattern as lazy-bi; see [Models](#models-configurable-and-local) |
| storage | **one DuckDB file**, node and edge tables, `fts` for text search | same engine as the knowledge base, runs on a laptop, no server; see [Storage](#storage) |
| text handling | structured sources parsed deterministically; prose extracted offline with a verbatim-span check | every fact traceable; nothing generated at query time |
| interfaces | **CLI first** (`designer`), then an **MCP server** over the same query functions, then a generated HTML graph view | the CLI is the test harness for the MCP tools |

### Repository

`endpoint-designer` is empty apart from a licence, and Luke added it for this.
Use it, and depend on `clinical-endpoints` (the knowledge-base repo) as a
pinned git dependency rather than copying code:

```toml
# endpoint-designer/pyproject.toml
dependencies = [
  "clinical-endpoints @ git+https://github.com/cashew-nut/clinical-study-endpoint-knowledge-base@<sha>",
  "duckdb>=2.0.0", "typer", "rich", "requests", "selectolax", "openpyxl", "pypdf",
]
[project.optional-dependencies]
mcp = ["mcp>=2.3,<3"]
```

Why separate:

* **Different grain.** The knowledge base is a corpus-wide warehouse over every
  registered study, keyed by NCT id. This is a curated, narrow graph keyed by
  *product, application, document and passage*, most of whose nodes (labels,
  EPARs, approval letters) the knowledge base has no table for.
* **Different rules.** The knowledge base is deterministic end to end and has no
  LLM anywhere. This needs offline LLM extraction for regulator prose. Keeping
  that out of the knowledge base keeps its guarantees intact.
* **Hackathon pace.** A narrow repo can move fast without touching a tested
  pipeline that already has 30 merged PRs behind it.

What is reused, not rewritten:

| from `clinical_endpoints` | used for |
|---|---|
| `vocab/` + `vocab.loader` | the endpoint dimensions every graph endpoint node is conformed to |
| `conform.pipeline.conform_row` | conforming CT.gov outcomes **and** label/SmPC endpoint text to the same ids |
| `ingest.ctgov_api.run_pull` | landing the trials (`--ta`, `--drug-class` filters already exist) |
| `results/` (dispersion, arm-role linker) | arm-level numbers from CT.gov, tagged control vs experimental |
| `ta/`, `drug_class/` resolvers | indication and mechanism axes (`il4_il13_inhibitor`, `jak_inhibitor` exist) |
| `usdm/` | later: emit a chosen precedent endpoint as a USDM `Endpoint` |

Vocabulary changes go **upstream** into the knowledge base as their own PRs, so
there is one endpoint library. The pilot already needs three (see
[What the worked example exposes](#what-the-worked-example-exposes)).

## The worked example: Dupixent, SOLO 1 and SOLO 2

What each source says, fetched 2026-12-16.

**FDA label** (openFDA `drug/label`, BLA761055, label effective 2026-04-22,
SPL set id `595f437d-…`). `clinical_studies` names the trials by NCT id in
prose, and `clinical_studies_table` holds Table 18 as structured HTML with the
trial names as column groups:

> Three randomized, double-blind, placebo-controlled trials (SOLO 1
> (NCT02277743), SOLO 2 (NCT02277769), and CHRONOS (NCT02260986)) … All three
> trials assessed the primary endpoint, the change from baseline to Week 16 in
> the proportion of subjects with an IGA 0 (clear) or 1 (almost clear) and at
> least a 2-point improvement.

| Table 18 (FAS), week 16 | SOLO 1 DUPIXENT 300 mg Q2W | SOLO 1 placebo | SOLO 2 DUPIXENT 300 mg Q2W | SOLO 2 placebo |
|---|---|---|---|---|
| randomised | 224 | 224 | 233 | 236 |
| IGA 0 or 1 responder | 38% | 10% | 36% | 9% |
| EASI-75 | 51% | 15% | 44% | 12% |

**ClinicalTrials.gov** (API v2, `resultsSection`). Same primary outcome, more
precision, and an arm the label leaves out:

| | placebo | 300 mg q2w | 300 mg qw |
|---|---|---|---|
| SOLO 1 (NCT02277743) | 10.3 | 37.9 | 37.2 |
| SOLO 2 (NCT02277769), n = 236 / 233 / 239 | 8.5 | 36.1 | 36.4 |

**Drugs@FDA** (openFDA `drug/drugsfda`): BLA761055, original approval
2017-03-28, Type 1 new molecular entity, with links to the approval letter, the
label PDF and the review package. 33 submissions since, each a dated label
version.

**EMA** (medicines report xlsx): Dupixent, EMEA/H/C/004390, dupilumab, ATC
D11AH05, MeSH `Dermatitis, Atopic; …`, marketing authorisation 2017-09-26,
indication text, EPAR URL. The EPAR's product information (SmPC 5.1) and public
assessment report are PDFs off that URL.

**PubMed** (E-utilities, `NCT02277743[si]`): 19 PMIDs. CT.gov's own
`referencesModule` marks one, **27690741** (the primary NEJM report), as
`RESULT`; the rest are `DERIVED` secondary analyses.

### As a graph

```mermaid
graph LR
  P[Product: Dupixent<br/>dupilumab] -->|HAS_APPLICATION| FDA[BLA761055<br/>FDA, 2017-03-28]
  P -->|HAS_APPLICATION| EMA[EMEA/H/C/004390<br/>EMA, 2017-09-26]
  FDA -->|DECIDED| D1[Decision: approved<br/>AD, adults]
  EMA -->|DECIDED| D2[Decision: authorised<br/>AD, adults]
  FDA -->|HAS_DOCUMENT| L[Label 2026-04-22<br/>§14 Table 18]
  EMA -->|HAS_DOCUMENT| S[SmPC §5.1 / EPAR]
  L -->|CITES| T1[Trial SOLO 1<br/>NCT02277743]
  L -->|CITES| T2[Trial SOLO 2<br/>NCT02277769]
  D1 -->|SUPPORTED_BY| T1
  D1 -->|SUPPORTED_BY| T2
  T1 -->|HAS_ENDPOINT primary| E[Endpoint: IGA 0/1 + ≥2-pt<br/>responder · wk16]
  T2 -->|HAS_ENDPOINT primary| E
  L -->|REPORTS 38% vs 10%| R1[Result SOLO 1 q2w]
  T1 -->|REPORTS 37.9 vs 10.3| R1
  PM[PMID 27690741] -->|REPORTS_RESULTS_OF| T1
  S -->|COMMENTS_ON| E
```

The point of the graph is the second path into the same result node: the
registry says 37.9%, the label says 38%, the paper says its own number, and a
query can show all three side by side with their sources.

### What the worked example exposes

Running today's `conform_row` over SOLO 1's registered primary outcome gives:

```
measurement_id = physicians_global_assessment_skin   (exact, from "IGA")
reference_id   = patient_baseline
timepoint      = single_fixed, Week 16
form_id        = not_stated            <- should be responder_proportion
direction_id   = decrease_is_better    <- wrong for a responder rate
(no threshold)                         <- "score 0 or 1 and ≥2-point reduction" not parsed
```

So the pilot owes three upstream vocabulary fixes before AD precedent queries
mean anything:

1. **Form.** "Percentage of participants with <instrument> score of 0 or 1"
   should resolve to `responder_proportion`, which then makes direction
   `increase_is_better`.
2. **Compound thresholds.** IGA 0/1 is two conditions: an absolute state
   (score ≤ 1) **and** a change (≥ 2-point improvement). The threshold parser
   handles one comparator. This needs a small structured threshold
   (`[{kind: absolute, op: <=, value: 1}, {kind: change, op: >=, value: 2}]`).
   The same shape covers EASI-75 (≥75% change) and PP-NRS ≥4-point improvement.
3. **Instrument identity.** IGA (sponsor-defined), vIGA-AD (the validated version
   that later programmes report) and psoriasis sPGA all collapse to
   `physicians_global_assessment_skin`. For precedent that distinction is
   exactly what a regulator comments on, so AD needs `iga_ad` and `viga_ad` as
   their own measurements under the same concept.

   *As built (M2):* `viga_ad` is its own measurement, but there is no `iga_ad`.
   A bare "IGA" names no disease, so which disease it scores comes from the
   trial's indication in this graph, not from the title. The compound
   threshold is the knowledge base's `threshold_components` column
   (`absolute` / `change` / `percent_change`), and `designer trace` prints it
   as "score ≤1 and change ≥2 points (decrease)".

## Scope for the pilot

**Indications:** moderate-to-severe atopic dermatitis (adult and adolescent)
first, then **COPD** (Luke's choice, 2026-12-16). COPD is the second
indication because it reuses the knowledge base's FEV1 work and has the
cleanest FDA/EMA contrasts in this whole area.

### Atopic dermatitis

**Products** (approval facts checked against openFDA `drugsfda` and the EMA
medicines report on 2026-12-16 unless marked):

| product | INN | class | FDA AD | EMA AD |
|---|---|---|---|---|
| Dupixent | dupilumab | IL-4Rα | yes | yes |
| Adbry / Adtralza | tralokinumab | IL-13 | yes (original approval, 2021-12-27) | yes |
| Ebglyss | lebrikizumab | IL-13 | yes (original approval, 2024-09-13) | yes |
| Nemluvio | nemolizumab | IL-31Rα | yes (its own BLA 761391, original approval 2024-12-13; BLA 761390 of 2024-08-12 is prurigo nodularis) | yes |
| Rinvoq | upadacitinib | JAK1 | yes (efficacy supplement 4, 2022-01-14) | yes |
| Cibinqo | abrocitinib | JAK1 | yes (original approval, 2022-01-14) | yes |
| Olumiant | baricitinib | JAK1/2 | **no** (current US label: RA, COVID-19, alopecia areata only) | **yes** |
| Opzelura, Zoryve, Vtama | ruxolitinib, roflumilast, tapinarof (topical) | | stretch | stretch |

Baricitinib is worth having on purpose: the same BREEZE-AD trials and
endpoints led to an EU authorisation and no US indication, which is the kind
of precedent contrast the SMEs asked about.

**Endpoints:** IGA/vIGA-AD 0/1 (+≥2-pt), EASI-75 and EASI-90, Peak Pruritus
NRS ≥4-point improvement, SCORAD, DLQI, POEM. That is the primary plus the key
secondaries of every pivotal AD programme above.

### COPD

| product | INN | class | FDA COPD | EMA COPD |
|---|---|---|---|---|
| Dupixent | dupilumab | IL-4Rα | yes (efficacy supplement 64, 2024-09-27) | yes |
| Nucala | mepolizumab | IL-5 | yes (efficacy supplement 7, 2025-05-22) | yes: CHMP positive opinion 2025-12-11 (EMA/VR/0000257645), in SmPC 4.1; the medicines report's indication column still lacked it on 2026-12-16 |
| Ohtuvayre | ensifentrine | PDE3/4 | yes (original approval, 2024-06-26) | **application withdrawn** 2025-10-30, while EMA was still evaluating the initial information; the company cited "a review of its priorities", so it is not a negative opinion |
| Daliresp / Daxas | roflumilast | PDE4 | yes (original approval, 2011-02-28) | yes (Daxas) |
| Fasenra, Tezspire | benralizumab, tezepelumab | IL-5R, TSLP | no COPD indication either side | stretch: registered COPD trials as "no precedent yet" |

The contrast to show off: ensifentrine was approved by FDA, while its EU
application was withdrawn before the CHMP gave any view. *Corrected while
building M5:* mepolizumab is no longer a US-only precedent. The EU added COPD
after the CHMP's December 2025 opinion, and the build reads EU standing from
SmPC section 4.1 because the medicines report lags.

**Endpoints:** annualised rate of moderate or severe exacerbations (the
primary in BOREAS, NOTUS and MATINEE), pre- and post-bronchodilator FEV1
change from baseline (week 12 / 52), FEV1 AUC0-12h (ensifentrine's primary),
SGRQ total score and responder (≥4-point), E-RS:COPD. Exacerbation rate is the
one the knowledge base's vocabulary has least experience with, so it is the
COPD-side equivalent of the IGA fixes above.

**Size:** roughly 13 products across both indications, 60–90 pivotal and
supportive trials, 25–35 labels and SmPCs (current plus the versions where the
indication was added), the EPARs, about 20 FDA review packages, and a few
hundred PubMed records. Comfortably under 2 GB with all PDFs cached; the
DuckDB file itself will be tens of MB.

## Sources

All of these were reached from the cloud environment on 2026-12-16 unless the
last column says otherwise.

| source | what it gives the graph | access | join key |
|---|---|---|---|
| ClinicalTrials.gov API v2 | trials, arms, registered endpoints, posted results, PMIDs | JSON, no auth (already used by the knowledge base) | NCT id |
| openFDA `drug/label` | label sections, `clinical_studies` prose, `clinical_studies_table` HTML, `set_id`, `effective_time` | JSON, no auth (240 req/min, 1k/day without a key; free key raises it); bulk zips at `download.open.fda.gov` | application number, NCT ids and trial acronyms in the text |
| openFDA `drug/drugsfda` | applications, submissions (ORIG/SUPPL, efficacy vs labelling), dates, URLs of letters, labels and reviews | JSON, no auth | application number |
| DailyMed SPL services | every historical version of a label, so you can see when an indication or a trial citation entered | XML/JSON, no auth | SPL set id |
| EMA medicines report | every centrally authorised product: INN, ATC, MeSH area, indication text, dates, EPAR URL; refreshed daily | one xlsx, no auth | EMA product number |
| EMA EPAR documents | SmPC §5.1 (trial results the EU accepted), public assessment report (the CHMP's discussion of endpoints) | PDFs off each EPAR page; EMA rate-limits (one 429 seen), so fetch slowly and cache | product number + document URL |
| EMA post-authorisation report | extensions of indication with dates | xlsx | product number |
| PubMed E-utilities | NCT → PMID (`[si]` field), abstracts | JSON/XML, 3 req/s without key, 10 with | PMID, NCT id |
| Europe PMC | open-access full text (methods, results tables) | JSON/XML REST | PMID / PMCID |
| FDA review packages and approval letters (Drugs@FDA, `accessdata.fda.gov`) | medical and statistical reviews: what FDA said about the endpoint; letters give the approved indication and post-marketing requirements | PDFs. **Blocked from the cloud container** by FDA's own bot detection (302 to an "abuse detection" page). Fetched on the laptop with [`scripts/fetch_fda_reviews.py`](../scripts/fetch_fda_reviews.py); see [FDA documents](#fda-documents-fetched-on-the-laptop) | application number |

Not available publicly and out of scope: FDA meeting minutes, EMA scientific
advice letters, CHMP day-120 lists of questions. EMA's clinical-study-report
portal (Policy 0070) needs an account and has terms of use, so it is left out.

## Data model

Two halves: **evidence** (documents and the passages quoted from them) and
**facts** (nodes and edges that each point at the passage that supports them).
A fact without a passage cannot be written.

### Evidence

```sql
document(doc_id, kind,              -- label | smpc | epar | review | approval_letter | publication | registry_record
         source, url, version,      -- version: SPL version, EPAR revision, CT.gov lastUpdate
         effective_date, fetched_at, sha256, cache_path)

passage(passage_id, doc_id, locator,  -- "§14.1 Table 18 row 'IGA 0 or 1'", "p.47 ¶3", "resultsSection.outcomeMeasures[0]"
        text, char_start, char_end)
-- passage gets a DuckDB fts index: BM25 search over all quoted text
```

### Facts (the graph)

Node tables, one per entity, each with a stable content-hash id like the
knowledge base's:

| node | key fields |
|---|---|
| `product` | brand name(s), INN, class (`drug_class_id` from the KB vocab) |
| `application` | agency (FDA / EMA), number, holder |
| `decision` | application, date, type (approval, extension of indication, refusal, withdrawal), indication text, population |
| `indication` | condition (MeSH), severity, population (adult / adolescent / paediatric), line of therapy |
| `trial` | NCT id, acronym, phase, design, N |
| `arm` | trial, label, dose/regimen, role (control / experimental) |
| `endpoint` | the **conformed** definition: KB `measurement_id`, `form_id`, `reference_id`, threshold (structured), timepoint |
| `trial_endpoint` | trial × endpoint × level (primary / key secondary / secondary) × verbatim registered text |
| `result` | trial_endpoint × arm × statistic (proportion, LS mean, …) × value × n × CI/p, plus **which source reported it** |
| `comment` | regulator statement about an endpoint, trial or result: agency, document, stance (`accepted`, `concern`, `requested_change`, `neutral`) |

One edge table, so the graph can be queried uniformly and exported as-is:

```sql
edge(src_type, src_id, rel, dst_type, dst_id,
     passage_id,          -- the evidence; NOT NULL
     method,              -- structured_parse | registry_api | llm_extract | manual
     confidence, built_at)
```

Relationships: `HAS_APPLICATION`, `DECIDED`, `FOR_INDICATION`, `HAS_DOCUMENT`,
`SUPPORTED_BY` (decision → trial, from the label/SmPC citing it in §14/§5.1),
`CITES` (document → trial), `HAS_ARM`, `HAS_ENDPOINT`, `REPORTS`
(document or trial → result), `REPORTS_RESULTS_OF` (publication → trial),
`COMMENTS_ON` (comment → endpoint / trial / result), `SAME_AS`
(endpoint ↔ endpoint across conformance variants).

**Precedent, defined:** an endpoint has regulatory precedent in an indication
when a path exists `decision(approved) -SUPPORTED_BY-> trial -HAS_ENDPOINT->
endpoint` with the endpoint at primary or key-secondary level. The strength of
that precedent is then shown, not scored: which agency, how many decisions,
how recent, whether the label reports the number, and any `comment` attached.

## How the database gets built (no live crawling)

```
designer build --scope ad          # runs every stage below, idempotent

1. fetch     -> cache/<source>/<key>/<fetched_at>.{json,xml,pdf,xlsx}   immutable, hashed
2. land      -> raw.*            one table per source shape, straight from cache
3. link      -> ids resolved:    INN <-> product <-> application <-> NCT <-> PMID
4. parse     -> label tables, SmPC 5.1 tables, CT.gov results     (deterministic)
5. extract   -> regulator prose -> comment + passage               (offline LLM, span-checked)
6. conform   -> every endpoint string through clinical_endpoints.conform_row
7. graph     -> node + edge tables, fts index, snapshot manifest
```

* **Fetch is the only stage that touches the network**, and only when asked.
  `build --offline` rebuilds everything from `cache/`. The query side opens the
  database read-only and never imports `requests`.
* **Linking is mostly free.** Labels name trials by NCT id in prose (Dupixent
  does); where only an acronym appears ("SOLO 1"), it is resolved against the
  CT.gov `acronym` field for the same sponsor and INN. Anything unresolved goes
  to a review table, like the knowledge base's review queues.
* **Label tables are structured.** `clinical_studies_table` is HTML with trial
  names as column groups and arms as sub-columns, so label results are parsed,
  not extracted. SmPC tables come out of PDF and need a table extractor plus a
  check against the CT.gov numbers (agreement within rounding is the test).
* **LLM extraction is limited to prose** (EPAR discussion, FDA review text,
  abstracts) and runs at build time. Each extracted claim must carry a quote
  that is found verbatim in the passage, or it is dropped. This is the same
  rule the PubMed extraction pilot proposed in November. Which model does it
  is configuration, not code: see [Models](#models-configurable-and-local).
* **Every answer prints the snapshot date** from the manifest.

### FDA documents (fetched on the laptop)

[`scripts/fda_review_urls.tsv`](../scripts/fda_review_urls.tsv) lists the 22
exact URLs, generated from openFDA `drugsfda` on 2026-12-16: the approval
letter and the review package for each in-scope FDA action (AD: Dupixent
original and adolescent supplement, Adbry, Ebglyss, Nemluvio, Rinvoq AD
supplement, Cibinqo; COPD: Dupixent COPD supplement, Ohtuvayre, Daliresp, and
the Nucala COPD letter, whose review FDA has not posted yet).

```bash
python3 scripts/fetch_fda_reviews.py --dry-run   # what it will fetch
python3 scripts/fetch_fda_reviews.py             # into cache/fda/, ~3 s between requests
```

It needs nothing but Python 3. Where a review row is a table-of-contents page
(`...TOC.html`), the script saves the page and fetches every PDF it links to
(medical, statistical, clinical pharmacology, summary review). It skips what
is already cached, so it can be stopped and re-run, records URL, SHA-256 and
fetch time in `cache/fda/manifest.json`, and stops with a message if FDA serves
its bot-detection page. `cache/` is gitignored; the build reads it from there.

## Models (configurable and local)

The build calls a model in exactly two places, and nothing at query time does:

| role | what it does | input size | needs |
|---|---|---|---|
| `triage` | is this passage about an endpoint, a trial result, or neither? which endpoint? stance (accepted / concern / requested change / neutral)? | one passage, ≤ ~2k tokens | a small model is enough |
| `extract` | pull the structured claim (trial, endpoint, statistic, arm, value, the regulator's point) and the verbatim quote that supports it | one passage plus the candidate trials and endpoints | a stronger model pays off |

Both go through one provider-neutral client modelled on lazy-bi's
`app/llmclient.py`: a single forced tool call per request (the tool's JSON
schema *is* the extraction schema), with the wire format chosen from the URL.
The settings follow lazy-bi's names with a `DESIGNER_` prefix, so the same
gateway values can be pasted across:

```bash
# .env (gitignored)
DESIGNER_LLM_API_KEY=...
DESIGNER_LLM_BASE_URL=                 # unset = Anthropic; any OpenAI- or Anthropic-compatible URL works
DESIGNER_LLM_PROVIDER=auto             # auto | anthropic | openai | azure | bedrock
DESIGNER_LLM_API_VERSION=              # only for a gateway fronting Azure's dated API
DESIGNER_LLM_MODEL=claude-sonnet-5-5   # default for both roles
DESIGNER_LLM_MODEL_TRIAGE=             # optional per-role override
DESIGNER_LLM_MODEL_EXTRACT=
# a role can also point at a different endpoint, e.g. triage on the laptop, extract via the gateway:
DESIGNER_LLM_TRIAGE_BASE_URL=http://localhost:11434/v1
```

`auto` treats `api.anthropic.com` and Bedrock as the Anthropic wire and
anything else as OpenAI-compatible, which covers a corporate gateway,
LiteLLM, OpenRouter, Azure's `/openai/v1/`, Ollama and LM Studio. `rules` is
also accepted as a model name: it runs the regex baseline instead, so a build
works with no model at all and `comment` nodes are simply fewer.

**Local on the MacBook (Apple silicon).** Three options, all reached the same
way, as an OpenAI-compatible URL on localhost:

* **Apple's on-device foundation model.** Apple exposes it only to Swift (the
  FoundationModels framework, macOS 26), so it is reached through a small
  community wrapper that serves it as an OpenAI-style API, such as `apfel` or
  `macafm` (both third-party; pick one when we get there). Its context window
  is 4,096 tokens per session, prompt and answer together, so it fits
  `triage` on one passage but not `extract` with candidate lists attached.
  It is free, offline and fast, which is what triage wants.
* **Ollama or LM Studio** with an open-weights model that fits in the
  MacBook's unified memory. This is the realistic fully local `extract`.
* **Mixed**, the likely default: triage locally, extract via the gateway or
  Anthropic, which sends only the passages triage kept.

Whatever the model, the verbatim-quote check is what makes its output
trustworthy, so a weaker local model costs recall (fewer comments found), not
correctness. That is measurable: the label tables give exact, parsed answers
for every trial result, so `designer eval extract --model ...` scores any
configured model against them before it is trusted on prose. This replaces the
fixed rules/Haiku/Opus comparison from the November pilot with "any model you
can configure".

## Storage

DuckDB, one file (`precedent.duckdb`), with the graph as node and edge tables.

* It is already the knowledge base's engine (2.0), so the reused modules and
  their tests work unchanged, and one connection can `ATTACH` the knowledge
  base warehouse for corpus-wide context (e.g. "how many registered AD trials
  used EASI-75 at all", beyond the approved ones).
* Graph traversal at this size (thousands of nodes) is a few joins or a
  recursive CTE. If path syntax is wanted, the `duckpgq` community extension
  adds SQL/PGQ `MATCH` queries on DuckDB 2.0 (it needs
  `SET active_grammar_extensions = ['duckpgq']`). Treat it as optional.
* `fts` gives BM25 over passages; `vss` can add embeddings later without
  changing store. *As built:* BM25 in Python (no extension download), and
  embeddings in a `FLOAT[n]` column searched with DuckDB's own
  `array_cosine_similarity`, so neither `fts` nor `vss` is needed (M8).

Rejected:

* **Neo4j**: needs a JVM server running on the laptop, and Cypher would be a
  second query language next to the knowledge base's SQL. Nothing at this size
  needs it. Export to it later is a CSV dump of `node_*` and `edge`.
* **Kùzu** (embedded graph DB, the obvious alternative): archived by its
  maintainers in October 2025. Community forks exist but nothing to bet a
  repo on.
* **SQLite**: fine for storage, but the reused pipeline is DuckDB-specific and
  results analytics are columnar.

## Interfaces

### 1. CLI (`designer`)

The CLI is how the graph gets proven, and each command is a thin wrapper over
a query function the MCP server will expose unchanged.

```
designer precedent --indication atopic-dermatitis --measurement iga --form responder --week 16
designer trace dupilumab                     # product -> decisions -> trials -> endpoints -> results
designer trial SOLO-1                        # one trial: arms, endpoints, results from every source
designer compare NCT02277743 NCT02277769     # side by side
designer comments --endpoint iga_0_1 --agency EMA
designer search "IGA validation"             # BM25 over every quoted passage
designer graph dupilumab --html out.html     # self-contained network view (Cytoscape.js)
```

Illustrative output for the first command:

```
Precedent: IGA 0/1 + ≥2-pt improvement, responder proportion, week 16
Indication: atopic dermatitis (moderate-to-severe, adult)       snapshot 2026-12-16

dupilumab · Dupixent                FDA approved 2017-03-28 · EMA authorised 2017-09-26
  SOLO 1  NCT02277743  primary   q2w 37.9% vs pbo 10.3%  (CT.gov)
                                     38%  vs     10%    (FDA label §14 Table 18)
  SOLO 2  NCT02277769  primary   q2w 36.1% vs pbo 8.5%   (CT.gov)
                                     36%  vs     9%     (FDA label §14 Table 18)
  CHRONOS NCT02260986  primary   +TCS 39% vs 12%         (FDA label §14 Table 18)
  publications  PMID 27690741 (primary results)
baricitinib · Olumiant              EMA authorised (AD) · FDA: no AD indication
  BREEZE-AD1 ...
...
3 regulator comments on this endpoint · `designer comments --endpoint iga_0_1`
```

### 2. MCP server (`designer mcp`)

stdio server on the official MCP Python SDK (2.x is current), so Claude
Desktop or Claude Code on the laptop can query it conversationally. Read-only.
Tools mirror the CLI one for one: `find_precedent`, `trace_product`,
`get_trial`, `compare_trials`, `get_regulatory_comments`, `search_evidence`,
`get_passage`. Each returns facts with their `passage_id`, document, locator
and URL, so the model can quote instead of paraphrase. The model does the
conversation; the database does the knowing.

### 3. Graph view

`designer graph` writes one self-contained HTML file (Cytoscape.js inlined)
for a product, trial or endpoint neighbourhood, so the network can be seen and
clicked without running anything. That is also the asset the vision deck can
screenshot.

## Milestones

Hackathon-sized. Each ends with something runnable.

| | deliverable | done when |
|---|---|---|
| M0 | scaffold: package, `designer` CLI, cache layer, git dependency on `clinical-endpoints` | `designer build --scope dupixent` fetches and caches all five source types |
| M1 | **Dupixent vertical slice**: CT.gov, label, Drugs@FDA, EMA row, PMIDs → graph | `designer trace dupilumab` prints the worked example above from the database, offline |
| M2 | upstream vocab PRs (form, compound threshold, `iga_ad`/`viga_ad`) | SOLO 1 conforms to `responder_proportion`, `increase_is_better`, threshold parsed |
| M3 | AD scope: all products in the table, label + SmPC tables parsed, label/registry cross-check | `designer precedent` works for IGA, EASI-75, PP-NRS; every label number agrees with CT.gov within rounding or is flagged |
| | *as built* | All seven products and 27 trials; every US label table placed, 106 of 116 label numbers agree with CT.gov and 10 are flagged (different analysis populations in ECZTRA 2/3 and ARCADIA). EU SmPC 5.1 tables (all seven products, read with pdfplumber from ruling lines and word positions): 199 SmPC numbers placed beside CT.gov, 198 agree. 128 SmPC rows are not placed because the vocabulary has no measurement for them yet (PP-NRS4, SCORAD, POEM, HADS, ADSS). |
| M4 | configurable model client (gateway, Anthropic, local) + `designer eval extract`; regulator comments from EPARs and the laptop-fetched FDA reviews | each AD product has its endpoint discussion as `comment` nodes with quotes; eval scores printed for at least one local and one hosted model |
| | *as built* | `llm.py` speaks the Anthropic Messages API, the OpenAI chat API (gateway, Ollama, LM Studio, an Apple on-device wrapper) and Azure, one forced tool call per request, set by `DESIGNER_LLM_*` with `triage`/`extract` overrides or `.env`; answers cached in `cache/llm/`. With no model configured, a rules baseline keeps sentences where the CHMP or FDA judges an endpoint (accepted, concern, requested change) and that name one of the product's measurements or trials: 24 comments from the eight EMA reports (all seven products). A model's comment is kept only if its quote is in the passage verbatim. The model path was run end to end here against a local OpenAI-compatible test server only: there is no model key in the build container, so the eval scores are still to be run on the laptop. |
| M5 | COPD: products and endpoints above, exacerbation-rate vocabulary upstream | `designer precedent exacerbation --indication copd` shows Dupixent, Nucala and Daxas as FDA precedent, and Ohtuvayre's withdrawn EU application |
| | *as built* | One database holds both indications (`build --scope all`, the default); `precedent --indication`; FDA and EMA standing per indication. EMA standing comes from the medicines report, or from SmPC 4.1, or as `application_withdrawn` with its date. There are 12 COPD trials. Knowledge-base PR 35 makes "Rate of … exacerbations" an event rate, adds CAT and SGRQ responders, and adds the SGRQ spellings. Label tables with one trial per row block (Dupixent's BOREAS/NOTUS) and the label's numbered trials (Daliresp's "Trial 5" and "Trial 6", curated to their NCT ids) are placed. Of 28 COPD label and SmPC values beside CT.gov, 19 agree. The 9 flagged values are 8 BOREAS/NOTUS FEV1 changes, which differ by 2 to 15 mL, and the BOREAS placebo rate (1.10 against 1.01). `check` now compares each value to the label's own rounding, and only percentages keep the 0.5-point tolerance. AD is unchanged for FDA (106 of 116 agree). For the EU SmPC, 160 of 169 agree; the 9 differences are DLQI means 0.1 to 0.7 points apart that the old 0.5 tolerance hid. The rules baseline finds 10 COPD regulator comments (Dupixent II/0079, Daxas EPAR, Nucala VR/0000257645). The Ohtuvayre withdrawal Q&A has no endpoint judgement in it. |
| M6 | MCP server + HTML graph view | the demo conversation runs in Claude Desktop against the local file |
| | *as built* | `designer mcp` is a read-only stdio server on the MCP Python SDK 2.3 with nine tools: `describe_database`, `find_precedent`, `trace_product`, `get_trial`, `compare_trials`, `get_regulatory_comments`, `search_evidence`, `get_passage` and `check_label_against_registry`. Each tool calls the query function behind a CLI command. It answers in compact JSON: one line per arm's number, ending in its passage id, so the largest answer is about 10k tokens. `designer mcp --config` prints the Claude Desktop entry with absolute paths. Each call opens the database read-only and closes it, so a rebuild never waits on the server. Search is BM25 in Python over all passages, so no DuckDB extension is downloaded. `designer graph` writes one HTML file with Cytoscape.js 3.35.1 inlined, centred on a product, trial, measurement or indication. Tested in process and over stdio with the SDK's client. It has not been run in Claude Desktop itself, which needs the laptop. |
| M7 | **publication evidence** (pre-regulatory): per-arm results from PubMed abstracts on the same trial, arm and endpoint nodes; pipeline compounds with no label added to the scope; PubMed searched by drug and indication as well as by NCT id | every abstract value carries source `publication`, a lower evidence grade than label, SmPC and registry, and a verbatim quote; where CT.gov has results for the same trial, extraction is scored against them (the November pilot's bars: precision ≥ 95 %, registry agreement ≥ 90 %) |
| | *as built* | Four products in development, each with its status and the date it was checked in `scope.py`: rocatinlimab (ROCKET-IGNITE and ROCKET-HORIZON, which have CT.gov results) and amlitelimab (COAST-1 and COAST-2) in AD; tozorakimab (OBERON and TITANIA) and itepekimab (AERIFY-1 and AERIFY-2, which have registry results but no paper) in COPD. The KB has no drug class for OX40 or IL-33. `fetch` gets PubMed efetch XML for each trial's results papers, and for each product, a search by drug and indication. `build` links an abstract to a trial by NCT id or by a trial name in its title. It reads an abstract only when its publication type or title says it reports a trial and the title does not say post hoc, pooled, subgroup, extension or "analysis of". The rules baseline (`parse/abstract.py`) read 182 numbers from 99 abstracts. 103 were kept: those with a trial, an arm and something an endpoint measures. 54 were placed on a registered endpoint in 15 trials, including all six pipeline trials with a paper. A model can do the reading instead (`publications.py`, a forced tool call); its numbers are kept only if quoted verbatim, and its answers are cached. Against CT.gov: all 31 publication numbers that sit beside a registry number agree. One of them was found on the way: ROCKET-IGNITE's paper reports vIGA-AD 0/1 with the ≥2-point reduction (77 of 326), and the registry's primary is the revised IGA (74 of 326). The two are now kept apart. Precision on the rest has been checked by hand on the pipeline abstracts only. The pilot's model comparison still needs the laptop. |
| M8 | **full text and search by meaning** (added 2026-12-17 for the hackathon): every cached document cut into passages; embeddings for each; keyword, semantic and hybrid search in the CLI and MCP | `designer eval search` scores the three modes on worded questions |
| | *as built* | `chunks.py` cuts the EMA reports and FDA reviews into the paragraphs the comment reader uses (so a comment's passage is the search passage), the SmPC's Annex I likewise, the US label's sections into sentence windows, abstracts whole and registry descriptions, eligibility and outcome definitions: 14,690 passages, 22,158 in all. `vectors.py` embeds 16,313 of them (not single numbers) with fastembed's bge-small-en-v1.5 on the CPU, or any OpenAI-compatible `/embeddings` endpoint (`DESIGNER_EMBED_*`), cached by text in `cache/embeddings.duckdb`. Search is hybrid by reciprocal rank fusion, falling back to keyword with a note. On 22 questions, hit@5 went from 55% (keyword on the old passages) to 77% (keyword, all passages), 96% (semantic) and 86% (hybrid); bge-base: 91% and 96%. See the README. |
| stretch | psoriasis; label version history from DailyMed | |

M1 is the proof of the idea. If it holds, M2–M7 are breadth. M7 was added on
2026-12-16 at Luke's request: ClinDev also wants to track competitor trials
from publications before they are registered results or on a label. Luke
placed it after the MCP server. Evidence
grades, strongest first: label or SmPC (regulator-reviewed), registry results,
publication (abstract or paper, pre-regulatory).

## Settled with Luke (2026-12-16)

1. Second indication: **COPD**.
2. Extraction model: an Anthropic key is available, but the model must be
   configurable, including through his gateway (the lazy-bi pattern) and a
   local option on his Apple silicon MacBook. See [Models](#models-configurable-and-local).
3. FDA review PDFs: fetched on his laptop with `scripts/fetch_fda_reviews.py`.

## Network access

The cloud environment for this project is currently set to **unrestricted**,
and every host below answered on 2026-12-16 except where noted. Nothing needs
adding today. If the environment is switched to *Limited*, these are the
domains to allow:

```
clinicaltrials.gov
api.fda.gov
download.open.fda.gov
dailymed.nlm.nih.gov
www.ema.europa.eu
eutils.ncbi.nlm.nih.gov
pubmed.ncbi.nlm.nih.gov
www.ncbi.nlm.nih.gov
ftp.ncbi.nlm.nih.gov
www.ebi.ac.uk
id.nlm.nih.gov
nlmpubs.nlm.nih.gov
rxnav.nlm.nih.gov
extensions.duckdb.org
community-extensions.duckdb.org
www.accessdata.fda.gov          # allowed by us, but FDA's bot detection still refuses the container
```

`extensions.duckdb.org` is for DuckDB's `fts` (and optionally `duckpgq` from
`community-extensions`). `rxnav`, `id.nlm.nih.gov` and `nlmpubs` are for
drug-name and MeSH normalisation. Keep "Allow package managers" ticked so `uv`
can reach PyPI.
