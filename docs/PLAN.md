# Plan: an endpoint precedent knowledge graph (immunology pilot)

> **Status: plan, nothing built.** Written 2026-12-16. Every source fact quoted
> below was fetched live on that date from the public APIs named beside it; the
> CLI output further down is illustrative, not the output of code that exists.

## The question this answers

Someone in clinical development is choosing a primary endpoint for a moderate-to-severe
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
| first scope | **atopic dermatitis**, ~9 approved systemic and topical products, their pivotal trials | dense, recent, both agencies, and one clean FDA/EMA disagreement (baricitinib) |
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

## Scope for the pilot

**Indication:** moderate-to-severe atopic dermatitis (adult and adolescent).
Psoriasis is the natural second indication (PASI/sPGA, deep precedent); COPD
with type-2 biologics is the natural third. Both are out of scope until AD works.

**Products** (approval facts checked against openFDA and the EMA report on
2026-12-16 unless marked):

| product | INN | class | FDA AD | EMA AD |
|---|---|---|---|---|
| Dupixent | dupilumab | IL-4Rα | yes | yes |
| Adbry / Adtralza | tralokinumab | IL-13 | yes (to confirm) | yes |
| Ebglyss | lebrikizumab | IL-13 | yes (to confirm) | yes |
| Nemluvio | nemolizumab | IL-31Rα | yes (to confirm) | yes |
| Rinvoq | upadacitinib | JAK1 | yes (to confirm) | yes |
| Cibinqo | abrocitinib | JAK1 | yes (to confirm) | yes |
| Olumiant | baricitinib | JAK1/2 | **no** (current US label: RA, COVID-19, alopecia areata only) | **yes** |
| Opzelura, Zoryve, Vtama | ruxolitinib, roflumilast, tapinarof (topical) | | stretch | stretch |

Baricitinib is worth having on purpose: the same BREEZE-AD trials and
endpoints led to an EU authorisation and no US indication, which is the kind
of precedent contrast endpoint designers ask about.

**Endpoints:** IGA/vIGA-AD 0/1 (+≥2-pt), EASI-75 and EASI-90, Peak Pruritus
NRS ≥4-point improvement, SCORAD, DLQI, POEM. That is the primary plus the key
secondaries of every pivotal AD programme above.

**Size:** roughly 9 products, 40–60 pivotal and supportive trials, 15–25
labels and SmPCs (current plus the versions where an AD indication was added),
the EPARs, and a few hundred PubMed records. Comfortably under 1 GB with all
PDFs cached; the DuckDB file itself will be tens of MB.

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
| FDA review packages (Drugs@FDA, `accessdata.fda.gov`) | medical and statistical reviews: what FDA said about the endpoint | PDFs. **Blocked from the cloud container** by FDA's own bot detection (302 to an "abuse detection" page). Works from a laptop browser; fetch on the laptop into `cache/` | application number |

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
  rule the PubMed extraction pilot proposed in November, and the same three-way
  comparison (rules, Haiku, Opus) applies if cost matters.
* **Every answer prints the snapshot date** from the manifest.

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
  changing store.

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
| M4 | regulator comments: EPAR assessment reports (and FDA reviews fetched on the laptop), span-checked extraction | each AD product has its endpoint discussion as `comment` nodes with quotes |
| M5 | MCP server + HTML graph view | the demo conversation runs in Claude Desktop against the local file |
| stretch | psoriasis, then COPD; label version history from DailyMed | |

M1 is the proof of the idea. If it holds, M2–M5 are breadth.

## Open questions for Luke

1. **Second indication**: psoriasis (richest endpoint precedent) or COPD
   (closer to the knowledge base's FEV1 work)?
2. **Extraction model**: is an `ANTHROPIC_API_KEY` available for the
   build-time prose extraction in M4, or should M4 start rules-only?
3. **FDA review PDFs** are blocked from the cloud container by FDA. Fine to
   fetch those on your laptop into `cache/` when we get to M4?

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
