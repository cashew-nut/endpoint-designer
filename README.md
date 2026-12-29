# endpoint-designer

Regulatory precedent for clinical endpoints, as a local knowledge graph.

Pick an indication and a candidate endpoint; get back the trials that used it,
what they reported, whether the FDA or EMA accepted it (and cited it in the
label or SmPC), what the regulator said about it, and the quoted source for
every fact. Built ahead of time from ClinicalTrials.gov, openFDA, DailyMed,
EMA and PubMed into one DuckDB file; nothing is crawled at question time.

Endpoints are conformed with the vocabulary and engine from
[clinical-study-endpoint-knowledge-base](https://github.com/cashew-nut/clinical-study-endpoint-knowledge-base).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.png">
  <img alt="Architecture: public sources are fetched once into a build on your laptop (fetch, parse, chunk and embed, conform to the knowledge base's endpoint standards), which writes one DuckDB graph where every value links to its quoted passage; the terminal, Claude over MCP and the precedent atlas read it." src="docs/architecture-light.png">
</picture>

The architecture on one page: [`docs/architecture.html`](docs/architecture.html)
(download it and open it in a browser; it works offline).

**Choosing a primary endpoint:** from an indication and a drug class (and
perhaps a candidate endpoint) to a recommended, specified and cited primary
endpoint, with its precedent, regulatory risks and planning numbers. Claude
runs the nine-step workflow over the MCP server's tools; see
[`docs/AGENT.md`](docs/AGENT.md).

<p align="center"><img alt="The endpoint selection workflow: nine steps from framing the brief to the write-up, each with the database tool it uses." src="docs/agent-workflow.svg" width="720"></p>

**Status:** milestones M0 to M7 of [`docs/PLAN.md`](docs/PLAN.md), in one
database you can query from the terminal, from Claude (an MCP server) or as a
clickable graph:

- **Atopic dermatitis**: seven products (Dupixent, Adtralza/Adbry, Ebglyss,
  Nemluvio, Rinvoq, Cibinqo and Olumiant), and two in development
  (rocatinlimab and amlitelimab).
- **COPD**: four products (Dupixent, Nucala, Ohtuvayre and Daliresp/Daxas),
  and two in development (tozorakimab and itepekimab).
- **Non-small cell lung cancer** (oncology pilot, in progress; see
  [`docs/ONCOLOGY.md`](docs/ONCOLOGY.md)): eight products (Keytruda, Tagrisso,
  Imfinzi, Opdivo, Rybrevant, Lumakras/Lumykras, Krazati and Exkivity) and
  their 31 trials. Each FDA approval also records the narrower indication it
  approved: setting, line of therapy, biomarker and combination partner.

The data come from the US labels, the EU SmPCs (section 4.1 for the authorised
indication and the efficacy tables in 5.1), the EMA medicines report,
ClinicalTrials.gov and PubMed, including per-arm results read from journal
abstracts. Quoted regulator comments come from the EMA assessment reports and
from your FDA review PDFs.

## Build and query the graph

You need only [uv](https://docs.astral.sh/uv/) (`brew install uv`). It
installs Python packages, including the knowledge base's endpoint vocabulary,
from the lockfile the first time you run anything.

```bash
uv run designer build                     # fetch what is missing into cache/, then build precedent.duckdb
uv run designer precedent IGA --primary   # every IGA/vIGA-AD primary endpoint, across products, with FDA/EMA standing
uv run designer precedent EASI-75 --week 16
uv run designer precedent exacerbation --indication copd --primary   # annualised exacerbation rates in COPD
uv run designer precedent PFS --indication nsclc --biomarker "KRAS G12C"   # oncology: by named endpoint and biomarker
uv run designer trace sotorasib           # oncology: accelerated approval, its basis and requirement, EU conditional MA
uv run designer trace dupilumab           # one product: decisions -> trials -> endpoints -> results, with sources
uv run designer trial "SOLO 1"            # one trial, every source's numbers with their passage ids
uv run designer compare "SOLO 1" "ECZTRA 1" BREEZE-AD1 --primary   # side by side on the same endpoint
uv run designer search "was the itch scale validated?" --source regulator   # by words and by meaning
uv run designer passage <id>              # the quote behind any number, with its document and URL
uv run designer graph copd                # graph-copd.html: click through products, trials, endpoints, decisions
uv run designer check                     # every FDA label and EU SmPC number beside the registry's, for the same endpoint and arm
uv run designer help                      # every command and option
```

`build` (through `fetch`) is the only command that uses the network, and only
for what isn't cached yet; `uv run designer build --offline` rebuilds from
`cache/` alone. `designer fetch` does **not** download the FDA review PDFs:
those come from a separate script you run on your laptop (see
[Getting the FDA review PDFs](#getting-the-fda-review-pdfs-on-your-laptop)).
You need both:

| Command | Downloads | Where it runs |
|---|---|---|
| `uv run designer fetch` (or `build`) | ClinicalTrials.gov, openFDA labels and approvals, EMA medicines report, each product's EU SmPC and EMA assessment reports, PubMed, FDA guidances and EMA guidelines | anywhere |
| `uv run scripts/fetch_fda_reviews.py` | FDA approval letters and review PDFs into `cache/fda/` | your laptop (FDA blocks servers) |

In a terminal, `build` shows two progress bars under its log: the build's
steps (one per product, then the full text, guidance, the database and the
search embeddings), and, when a model is configured, the model calls still to
make, with the run's spend so far and the time left. To know that total,
`build` first counts the calls (about half a minute, the same pass as
`build --estimate`) and prints it with its likely cost; `--no-count` skips it.
When the build is done it draws again every `graph-*.html` atlas in the folder
that was drawn from this database, the same way, so the pages match the
database (`graph-all.html` if there is none yet; `--no-graph` skips it).

Last, `build` says what changed since the build before: trials, endpoints,
regulatory decisions and results added or removed, and the rows gained or lost
per table. It prints a few lines and writes the whole list to
`precedent.diff.md`, beside the database. It compares with the database it is
about to replace, or, when that is gone, with `precedent.snapshot.json`, the
counts and ids each build leaves for the next. An endpoint that conforms
differently shows as one removed and one added, since its id is its conformed
dimensions.

```text
  since the build of 2026-12-21T21:16:38+00:00:
    trials +23 -0  (+NCT03131648 ECZTRA 1; +NCT03160885 ECZTRA 2; +NCT03334396 BREEZE-AD1; ...)
    regulatory decisions +13 -0  (+EMA marketing_authorisation Cibinqo 2021-12-09; ...)
    results +3,928 -0  (+NCT03796676 · ctgov (x688); +NCT03720470 · ctgov (x490); ...)
    other rows: arm +188, comment +19, document +240, edge +5,149, passage +6,475, ...
  what changed: precedent.diff.md
```

`build` and `fetch` cover every indication (`--scope all`). Use `--scope copd`
for one indication only. `precedent --indication copd` (or `atopic`) keeps one
indication's trials. A product's FDA and EMA standing is shown for that
indication: Dupixent's AD approval in 2017 and its COPD supplement in 2024 each
appear under their own indication. An EU application that was withdrawn shows as
such: Ohtuvayre's EMA standing is `application withdrawn 2025-10-30`.

The first full build downloads about 150 records and takes a few minutes (EMA
rate-limits its PDFs, so `fetch` waits and retries when told to slow down); a
rebuild from the cache takes about 20 seconds (PDFs are read on every core
while the rest of the build runs). Excerpt of
`precedent IGA --primary --week 16`:

```
Adtralza (tralokinumab, il4_il13_inhibitor)  FDA: approval 2021-12-27; efficacy supplement 2023-12-14  ·  EMA: indicated (authorised since 2021-06-17)
  ECZTRA 1 NCT03131648 · primary · physicians_global_assessment_skin · responder_proportion · Week 16 · score ≤1
    ClinicalTrials.gov   Placebo Q2W                     14/197 (7.1%)  n=197
    ClinicalTrials.gov   Tralokinumab 300 mg Q2W        95/601 (15.8%)  n=601
    FDA label            Placebo Q2W                                7%  n=197
    FDA label            Tralokinumab 300 mg Q2W                   16%  n=601
    EU SmPC              Placebo Q2W                              7.1%  n=197
    EU SmPC              Tralokinumab 300 mg Q2W                 15.8%  n=601

Dupixent (dupilumab, il4_il13_inhibitor)  FDA: approval 2017-03-28; efficacy supplement 2019-03-11  ·  EMA: indicated (authorised since 2017-09-26)
  SOLO 1 NCT02277743 · primary · physicians_global_assessment_skin · responder_proportion · Week 16 · score ≤1 and change ≥2 points (decrease)
    ClinicalTrials.gov   Placebo                                  10.3  n=224
    ClinicalTrials.gov   Dupilumab 300 mg q2w                     37.9  n=224
    FDA label            Placebo                                   10%  n=224
    FDA label            Dupilumab 300 mg q2w                      38%  n=224
    EU SmPC              Placebo                                10.3 %  n=224
    EU SmPC              Dupilumab 300 mg q2w                   37.9 %  n=224

Olumiant (baricitinib, jak_inhibitor)  FDA: not approved for this indication  ·  EMA: indicated (authorised since 2017-02-13)
  BREEZE-AD1 NCT03334396 · primary · physicians_global_assessment_skin · responder_proportion · Week 16 · score ≤1 and change ≥2 points (decrease)
```

`check` lists every FDA label, EU SmPC and publication number beside the registry's. Most
agree within rounding: 106 of 116 label numbers and 198 of 199 SmPC numbers.
The ones that differ are flagged, and each has a reason you can see: the US
label counted a different analysis population (ECZTRA 2 and 3; the SmPC uses
the registry's), or only subjects with a baseline itch score of at least 4
(ARCADIA). Pass `--strict` to make it exit 1 when anything differs.

SmPC tables come out of a PDF, so the parser rebuilds each table from where
its words sit: a header cell spanning several columns is a group ("SOLO 1
Week 16"), one over a single column is the arm, superscript footnote marks are
dropped by font size, and only the part of section 5.1 about the scope's
indication is read (Rinvoq's SmPC covers twelve).

### Commands

Generated by `uv run designer help --markdown`; a test fails when this list
and the code disagree.

<!-- commands:start -->
- `uv run designer fetch`: Download a scope's public sources into the cache: ClinicalTrials.gov, openFDA labels and approvals, the EMA medicines report, PubMed, FDA and EMA guidance. Not the FDA review PDFs: FDA blocks scripted downloads from servers, so those come from `uv run scripts/fetch_fda_reviews.py`, run once on a laptop.
  - `--scope`: 'all' (atopic_dermatitis, copd, nsclc), or one or more of dupixent, atopic_dermatitis, copd, nsclc, comma-separated
  - `--cache`: download cache directory
  - `--refresh`: re-download what is already cached
- `uv run designer build`: Fetch what is missing (unless --offline), then build the graph database from the cache, and redraw its atlases.
  - `--scope`: 'all' (atopic_dermatitis, copd, nsclc), or one or more of dupixent, atopic_dermatitis, copd, nsclc, comma-separated
  - `--cache`: download cache directory
  - `--db`: graph database file
  - `--offline`: build from the cache only, with no model calls; fail if a source is missing
  - `--model`: model that reads regulator prose for comments; default DESIGNER_LLM_* settings, else 'rules'
  - `--budget`: most to spend on model calls in this run, in USD (default DESIGNER_LLM_BUDGET_USD): past it the run makes no more calls and finishes from the answers it has; a rerun reuses them
  - `--estimate`: count the model calls the build would make and what they would cost, without making any or changing the database
  - `--quiet-calls`: no line per model call, only the totals
  - `--count`: with a model, first count the calls to make (about half a minute), for the progress bar and a cost estimate
  - `--graph`: afterwards, draw again every graph-*.html atlas here that was drawn from this database (graph-all.html if none)
- `uv run designer trace`: Product -> regulatory decisions -> its trials -> endpoints -> results, with sources.
  - `INN`: INN or brand, e.g. dupilumab
  - `--db`: graph database file
  - `--secondary`: include secondary endpoints
  - `--json`: print JSON instead
- `uv run designer precedent`: Every trial endpoint on a measurement (oncology: or a named endpoint such as PFS) across products, with each product's FDA and EMA standing.
  - `MEASUREMENT`: measurement id, synonym or word: IGA, EASI-75, PP-NRS, easi; oncology also a named endpoint: PFS, OS, DoR
  - `--db`: graph database file
  - `--primary`: primary endpoints only
  - `--form`: only this form, e.g. responder_proportion
  - `--week`: only this timepoint, e.g. 16
  - `--exact`: only the named measurement, not others of the same concept
  - `--indication`: only trials in this indication: copd, atopic_dermatitis, nsclc or a word of its name
  - `--biomarker`: oncology: only trials in this biomarker group, e.g. "KRAS G12C", EGFR (every EGFR alteration), "PD-L1 TPS"
  - `--line`: oncology: only trials in this line of therapy: first, second (and later), later
  - `--setting`: oncology: only trials in this setting: metastatic, adjuvant, neoadjuvant, perioperative, consolidation, stage_iii
  - `--class`: only products of this drug class (e.g. "IL-13 inhibitor", jak_inhibitor), else its family, else every class; says which
  - `--json`: print JSON instead
- `uv run designer check`: Cross-check every FDA label, EU SmPC and publication number against ClinicalTrials.gov for the same endpoint and arm.
  - `--db`: graph database file
  - `--tolerance`: allowed difference for a percentage, in points (labels round to whole percentages); other values must agree to the label's own rounding
  - `--strict`: exit 1 when any label or SmPC value differs
- `uv run designer comments`: What the CHMP and FDA said about endpoints, each with its verbatim quote and page.
  - `PRODUCT`: INN or brand; all products when left out
  - `--db`: graph database file
  - `--measurement`: only comments on this measurement, e.g. IGA, EASI
  - `--stance`: accepted, concern, requested_change or neutral
  - `--agency`: EMA or FDA
  - `--json`: print JSON instead
- `uv run designer trial`: One trial: products, arms, every endpoint with numbers from each source and their passage ids, the label sentences that cite it, and regulator comments.
  - `TRIAL`: NCT id or trial name, e.g. SOLO 1, BOREAS, Trial 5
  - `--db`: graph database file
  - `--json`: print JSON instead
- `uv run designer compare`: Trials side by side, lined up on the same measurement, form and timepoint, with each arm's numbers.
  - `TRIALS`: two or more NCT ids or trial names; quote names with spaces: "SOLO 1" "ECZTRA 1"
  - `--db`: graph database file
  - `--primary`: primary endpoints only
  - `--json`: print JSON instead
- `uv run designer search`: Search every passage, by words and by meaning: label and SmPC text, the regulator reports in full, registry records, abstracts, guidance.
  - `TEXT`: a question or words to look for, e.g. "was the itch scale validated"
  - `--db`: graph database file
  - `--source`: only one kind of document: regulator, label, registry, publication, approval, guidance
  - `--product`: only documents about this product (INN or brand)
  - `--mode`: hybrid (words and meaning, fused), semantic (meaning: embeddings), keyword (BM25 on the words); auto is hybrid when the database has embeddings
  - `--limit`: most passages to show
  - `--json`: print JSON instead
- `uv run designer guidance`: The FDA guidances and EMA guidelines for an indication, and the paragraphs that answer a question.
  - `INDICATION`: an indication id or a word of its name: copd, nsclc, atopic
  - `QUESTION`: what to look for, e.g. "SGRQ responder threshold"
  - `--db`: graph database file
  - `--limit`: most passages to show
  - `--json`: print JSON instead
- `uv run designer passage`: One passage verbatim, with its document, locator and URL, and what the graph built from it.
  - `PASSAGE_ID`: a passage id from trial, search or --json output
  - `--db`: graph database file
  - `--json`: print JSON instead
- `uv run designer graph`: Write the precedent atlas: the graph (or the part around a product, trial, measurement or indication) as one HTML file that opens offline.
  - `FOCUS`: a product, trial, measurement or indication to centre on, e.g. dupilumab, "SOLO 1", IGA, copd; the whole database when left out
  - `--db`: graph database file
  - `--indication`: only this indication: copd, atopic_dermatitis, nsclc or a word of its name
  - `--secondary`: draw secondary endpoints when the page opens (they are always in the file, behind a switch)
  - `--out`: HTML file to write; default graph-<focus>.html
- `uv run designer mcp`: Run the read-only MCP server over stdio, for Claude Desktop or Claude Code (see --config).
  - `--db`: graph database file
  - `--config`: print the Claude Desktop / Claude Code settings for this server instead of running it
- `uv run designer models`: Show which model each role uses (from DESIGNER_LLM_* / DESIGNER_EMBED_* or .env), and with --check, that each one answers.
  - `--check`: send each configured model two short passages whose answers are known, and show its answers and timing; download the embedding model if it is not here yet
  - `--embed-urls`: print the embedding model's file URLs, to download in a browser, and exit
  - `--embed-import`: copy the embedding model's files from this folder (e.g. ~/Downloads) into cache/models/, and exit
  - `--cache`: download cache directory
- `uv run designer advise`: Run the endpoint selection workflow headless: a model works through the select_endpoint prompt over the MCP tools and writes its recommendation (docs/AGENT.md). People usually run it in Claude over `designer mcp`.
  - `INDICATION`: indication: atopic dermatitis, copd, nsclc
  - `--class`: drug class, e.g. "IL-13 antibody", "KRAS G12C inhibitor"
  - `--question`: what to decide, e.g. "week 12 or week 16?"; default: which primary endpoint, and how to specify it
  - `--model`: model to run; default DESIGNER_LLM_* settings (DESIGNER_LLM_MODEL_ADVISE for this role)
  - `--max-turns`: most model turns before it must answer
  - `--max-tokens`: longest single model reply, in tokens (an answer cut off there is continued, up to three times)
  - `--minutes`: time for the brief; past it the model is asked to write its answer from what it has
  - `--out`: also save the answer and every tool call to this JSON file
  - `--db`: graph database file
  - `--json`: print JSON instead
- `uv run designer help`: List every command and its options (generated from the commands themselves).
  - `--markdown`: print the README's command list
- `uv run designer eval extract`: Score a model's reading of results tables against the parsed FDA label tables (recall, precision, quoted).
  - `--scope`: one of: dupixent, atopic_dermatitis, copd, nsclc
  - `--cache`: download cache directory
  - `--model`: model to score; default DESIGNER_LLM_* settings
  - `--limit`: score only the first N label tables
  - `--json`: print JSON instead
- `uv run designer eval search`: Score keyword, semantic and hybrid search on 22 worded questions (hit@1, hit@5, MRR@10, P@10).
  - `--db`: graph database file
  - `--show`: also list each question with the rank of its first relevant passage per mode
  - `--json`: print JSON instead
- `uv run designer eval advise`: Score the endpoint selection workflow on 14 briefs (AD, COPD, NSCLC and two outside the database): cited passages exist (the gate), numbers come from tool answers, the rubric's facts and risks appear, and out-of-scope briefs are declined.
  - `--db`: graph database file
  - `--model`: model to score; default DESIGNER_LLM_* settings (DESIGNER_LLM_MODEL_ADVISE)
  - `--only`: run only the scenarios whose id contains this, e.g. ad- or copd
  - `--judge`: also have the judge model grade each answer (DESIGNER_LLM_MODEL_JUDGE)
  - `--scenarios`: a scenarios file in place of the 14 built in
  - `--out`: where to keep answers; default <cache>/advise/<model>
  - `--cache`: download cache directory
  - `--max-turns`: most model turns per brief
  - `--max-tokens`: longest single model reply, in tokens (an answer cut off there is continued, up to three times)
  - `--minutes`: time per brief; past it the model is asked to write its answer from what it has
  - `--max-tool-calls`: tool calls per brief; past it the model is asked to write its answer from what it has
  - `--resume`: score the briefs that already have a saved answer from it, and run only the others
  - `--rescore`: score the saved answers again, calling no model (after a change to the scoring)
  - `--json`: print JSON instead
- `uv run designer eval backtest`: Hide a product (its trials, results, documents and every passage naming it) from a copy of the database, ask the workflow the question its sponsor faced, and score the answer against what the sponsor registered and the regulators accepted (6 cases: Ebglyss, Nemluvio, Rinvoq, Ohtuvayre, Nucala, Krazati).
  - `--db`: graph database file
  - `--model`: model to run; default DESIGNER_LLM_* settings (DESIGNER_LLM_MODEL_ADVISE)
  - `--only`: run only the cases whose id contains this, e.g. ebglyss
  - `--out`: where to keep answers and the databases without each product; default <cache>/backtest/<model>
  - `--cache`: download cache directory
  - `--max-turns`: most model turns per case
  - `--max-tokens`: longest single model reply, in tokens
  - `--minutes`: time per case
  - `--json`: print JSON instead
- `uv run designer select brief`: Resolve a brief's words to the database's terms: the indication, the drug class (with the products of that class and its family), and a candidate endpoint conformed (measurement, form, threshold, timepoint).
  - `INDICATION`: indication: atopic dermatitis, copd, nsclc, or a word of it
  - `--class`: drug class, e.g. "IL-13 inhibitor", "JAK inhibitor", kras_g12c_inhibitor
  - `--endpoint`: a candidate endpoint in words, e.g. "IGA of 0 or 1 and a reduction of at least 2 points"
  - `--timepoint`: its timepoint, e.g. "week 16"
  - `--db`: graph database file
- `uv run designer select landscape`: Every endpoint used as a primary in an indication, grouped into families (IGA and vIGA-AD together) and ranked by how often an FDA label or EU SmPC reports it: the candidates to choose from.
  - `INDICATION`: indication: atopic dermatitis, copd, nsclc
  - `--class`: mark trials of this drug class and its family
  - `--phase3`: phase 3 trials only
  - `--limit`: most candidate endpoint families to show
  - `--db`: graph database file
  - `--json`: print JSON instead
- `uv run designer select endpoint`: What the knowledge base's vocabulary says about a measurement and the variants that share its concept: score range, minimal clinically important difference where recorded, synonyms, and the trials that used each.
  - `MEASUREMENT`: measurement id, synonym or word: IGA, EASI, FEV1
  - `--db`: graph database file
- `uv run designer select numbers`: Placebo (or control) and active results per trial on an endpoint, from the most precise source, their spread across trials and a sample-size sketch: inputs for a statistician, not a sample size.
  - `MEASUREMENT`: measurement: IGA, EASI, exacerbation, FEV1
  - `--indication`: only trials in this indication
  - `--form`: only this form, e.g. responder_proportion
  - `--week`: only this timepoint, in weeks
  - `--criterion`: only this responder criterion, in words, e.g. "IGA of 0 or 1 and a reduction of at least 2 points"
  - `--class`: also summarise this class's trials
  - `--primary`: primary endpoints only
  - `--power`: power for the sample-size sketch: 0.8, 0.85, 0.9 or 0.95
  - `--db`: graph database file
  - `--json`: print JSON instead
- `uv run designer select design`: A draft primary endpoint (and timepoint and comparator) against every precedent trial with the same endpoint family, dimension by dimension: what matches and how each trial differs.
  - `ENDPOINT`: the draft primary endpoint in words, e.g. "IGA of 0 or 1 and a reduction of at least 2 points"
  - `--indication`: indication: atopic dermatitis, copd, nsclc
  - `--timepoint`: the draft timepoint, e.g. "week 16"
  - `--control`: the draft comparator: placebo or active
  - `--class`: mark trials of this drug class and its family
  - `--db`: graph database file
  - `--json`: print JSON instead
- `uv run designer select usdm`: The chosen endpoint as CDISC USDM 4.0 JSON: an Objective holding the Endpoint (a syntax template tied to the knowledge base's vocabulary) and an Estimand, with what was filled in by default and what is still open.
  - `ENDPOINT`: the chosen endpoint in words, e.g. "proportion with IGA of 0 or 1 and a reduction of at least 2 points from baseline"
  - `--indication`: indication: atopic dermatitis, copd, nsclc
  - `--timepoint`: e.g. "Week 16"
  - `--level`: primary, secondary or exploratory
  - `--population`: analysis population; default all randomised participants
  - `--treatment`: e.g. "Drug X 300 mg every 2 weeks"
  - `--comparator`: e.g. placebo
  - `--event`: an intercurrent event and its strategy, as EVENT=STRATEGY, e.g. "rescue medication=composite"; repeat for each. Strategies: treatment_policy, composite, hypothetical, while_on_treatment, principal_stratum
  - `--db`: graph database file
<!-- commands:end -->

Run the tests with `uv run pytest` (offline, against recorded payloads in
`tests/fixtures/`).

## Guidance

`build` also indexes the FDA guidances and EMA scientific guidelines that say
what an endpoint should be, whole, from `www.fda.gov/media` and EMA's
documents. Each is tied to the indications it applies to, and its paragraphs
are searchable (`search --source guidance`).

| Applies to | Agency | Document | Status |
|---|---|---|---|
| COPD | FDA | COPD: Use of the St. George's Respiratory Questionnaire as a PRO Assessment Tool | final, 2018 |
| COPD | EMA | Guideline on clinical investigation of medicinal products in the treatment of COPD | final, 2012 |
| oncology | FDA | Clinical Trial Endpoints for the Approval of Cancer Drugs and Biologics | final, 2018 |
| NSCLC | FDA | Clinical Trial Endpoints for the Approval of Non-Small Cell Lung Cancer Drugs and Biologics | final, 2015 |
| oncology | FDA | Clinical Trial Considerations to Support Accelerated Approval of Oncology Therapeutics | draft, 2023 |
| oncology | EMA | Guideline on the clinical evaluation of anticancer medicinal products (Rev. 6) | final, 2023 |
| every trial | FDA | E9(R1) Estimands and Sensitivity Analysis in Clinical Trials (ICH) | final, 2021 |
| every trial | FDA | Multiple Endpoints in Clinical Trials | final, 2022 |

Neither agency has a disease guidance for atopic dermatitis, so it gets the
two statistics guidances only. The list is `GUIDANCE` in
[`scope.py`](src/endpoint_designer/scope.py).

```bash
uv run designer guidance copd "SGRQ responder threshold"
uv run designer guidance nsclc "response rate in a single-arm trial"
```

## Ask Claude: the MCP server

`uv run designer mcp` serves the database to Claude Desktop or Claude Code on
your laptop over MCP (stdio, read-only). The model holds the conversation; the
database holds the facts, each with a passage id that the model can open for
the exact quote, document and page.

```bash
uv run designer build            # once, so precedent.duckdb exists
uv run designer mcp --config     # prints the settings below with this checkout's paths filled in
```

**Claude Desktop:** paste the printed `mcpServers` entry into
`~/Library/Application Support/Claude/claude_desktop_config.json` (Settings ›
Developer › Edit Config opens it), then quit Claude Desktop fully (⌘Q, not just the window) and reopen it. The
tools appear under the connector menu as *endpoint-designer*.

**Claude Code:** from the checkout,
`claude mcp add endpoint-designer -- uv run --directory "$PWD" designer mcp --db "$PWD/precedent.duckdb"`.

The tools mirror the commands:

| tool | what it answers | command |
|---|---|---|
| `describe_database` | which indications, products (with FDA/EMA standing) and trials are in it, and its build date | |
| `find_precedent` | every trial endpoint on a measurement, with each arm's numbers by source | `precedent` |
| `trace_product` | one product's decisions, trials, endpoints and regulator comments | `trace` |
| `get_trial` | one trial in full | `trial` |
| `compare_trials` | trials lined up on the same measurement, form and timepoint | `compare` |
| `get_regulatory_comments` | what the CHMP or FDA said about endpoints, quoted | `comments` |
| `search_evidence` | search by words and by meaning over every passage, the regulator reports in full included | `search` |
| `find_guidance` | the FDA guidances and EMA guidelines for an indication, and the paragraphs that answer a question | `guidance` |
| `get_passage` | one passage verbatim, with document, locator and URL | `passage` |
| `check_label_against_registry` | label and SmPC numbers beside ClinicalTrials.gov's | `check` |
| `resolve_brief` | an indication, drug class and candidate endpoint in your words, resolved to the database's terms | `select brief` |
| `endpoint_landscape` | the primary endpoints used in an indication, grouped and ranked by regulator reporting | `select landscape` |
| `describe_endpoint` | an instrument's range, MCID, synonyms and variants | `select endpoint` |
| `planning_numbers` | comparator and active results per trial, their spread and a sample-size sketch | `select numbers` |
| `check_design` | a draft endpoint, timepoint and comparator against every precedent trial | `select design` |
| `specify_usdm` | the chosen endpoint as USDM 4.0: objective, endpoint (syntax template) and estimand | `select usdm` |
| `show_graph` | the interactive graph in the chat, around a product, trial, measurement or indication | `graph` |

`find_precedent` also takes a `drug_class` (`precedent --class`): the class's
own trials first, then its family's, then the whole indication.

**The `select_endpoint` prompt** carries the endpoint selection workflow
([`docs/AGENT.md`](docs/AGENT.md)): pick it from Claude's prompt list, give
the indication, the drug class and your question, and Claude works through
the steps with these tools. `uv run designer advise` runs the same prompt
headless with your configured model, and `uv run designer eval advise`
scores it on 14 briefs.

Things to ask it:

* *"Show me the graph around Dupixent."* then, with a trial clicked, *"What did
  the regulators say about this one?"*
* *"We're planning a phase 3 in moderate-to-severe atopic dermatitis with IGA
  0/1 and a ≥2-point improvement at week 16 as the primary endpoint. Who has
  used that, what did they get, and did the FDA and EMA accept it? Quote the
  regulator."*
* *"Compare SOLO 1, ECZTRA 1 and BREEZE-AD1 on their primary endpoints."*
* *"In COPD, which products have an exacerbation-rate claim in the US and EU,
  and why did roflumilast get a restricted indication in Europe?"*
* *"Do the Dupixent COPD label numbers match ClinicalTrials.gov?"*
* *"What did the CHMP say about conjunctivitis with IL-13 blockers? Quote the
  assessment reports."* (search by meaning over the reports' full text)
* *"We have an anti-OX40 antibody for moderate-to-severe atopic dermatitis.
  Which primary endpoint should the phase 3 use, and how should we specify
  it?"* (the selection workflow)

### The graph in the chat

`show_graph` is an [MCP App](https://modelcontextprotocol.io/extensions/apps/overview):
in Claude Desktop the [precedent atlas](#the-graph-view-the-precedent-atlas)
opens in the conversation, or beside it where Claude has a side panel, with its
views, search, filters and quotes.

![The precedent atlas in a chat's side panel, centred on COPD](docs/graph-chat.png)

- **Claude moves it.** Ask for another drug, trial, endpoint or indication, for
  the *strata* or *matrix* view, or for one trial picked out.
- **Claude knows what you click.** The trial, product, line or comment you
  select goes along with your next message, so "this trial" means that one.
- **Pictures.** The download button saves the network or strata view as a PNG.

The page runs in Claude's sandbox with no network: it gets its graph from this
server through Claude, and links open in your browser after Claude asks. Claude
Code has no place to draw it, so there `show_graph` answers in text and names the
`designer graph` command that writes the same graph as a file. After updating
this checkout, restart Claude Desktop to load the new tool.

The server opens the database read-only for each call and closes it again, so
you can rebuild while Claude Desktop is running.

## Search by words and by meaning

The structured tools answer "who used this endpoint and what did they get".
`search` (and the MCP tool `search_evidence`) answers everything else, such as
"why did the CHMP restrict roflumilast?" or "eye problems with IL-13
antibodies", from the documents' own text.

**What is searched.** Every passage in the database. Besides the passages the
graph quotes as evidence (label sentences and table cells, registry values,
the regulator paragraphs behind comments), `build` cuts each cached document
into passages of its own text, so search sees all of it:

| Document | Cut into | Locator |
|---|---|---|
| EMA assessment reports, FDA reviews (laptop) | paragraphs, as the comment reader finds them; a paragraph over 300 words is cut at sentence ends | `p.47 ¶3`, `p.47 ¶3 · part 2` |
| EU SmPC (Annex I only, not the leaflet) | paragraphs | `p.12 ¶4` |
| FDA guidances and EMA guidelines | paragraphs, without the margin line numbers | `p.6 ¶4` |
| US label sections (indications, dosage, warnings, adverse reactions, populations, pharmacology, clinical studies) | windows of whole sentences, about 180 words | `clinical_studies chars 1200-2310` |
| PubMed abstracts | title and abstract | `abstract` |
| ClinicalTrials.gov records | summary, description, eligibility, each outcome's definition | `protocolSection.eligibilityModule.eligibilityCriteria chars 0-1460` |

That is about 14,700 more passages (22,000 in all; the EMA reports alone give
about 9,500 paragraphs, of which the graph quoted 34 before). A
regulator paragraph that a comment quotes is the same passage as the search
passage for it, so a search hit on it is the comment's own evidence. Every
hit has a passage id: `designer passage <id>` shows it with its document, page
and URL.

**How.** Three modes, `--mode` on the CLI and `mode` on the MCP tool:

* `keyword`: BM25 over the words, in Python. Best for exact terms, trial names
  and NCT ids.
* `semantic`: each passage with words in it (not single numbers such as table
  cells) has an embedding in `graph.embedding`, a `FLOAT[384]` column in the
  same DuckDB file. A question is embedded with the same model and compared by
  DuckDB's `array_cosine_similarity` over every vector (milliseconds at this
  size, so no index and no extension). Best when the question's words differ
  from the document's ("flare-ups" for exacerbations, "eye inflammation" for
  conjunctivitis).
* `hybrid` (the default when the database has embeddings): both lists fused by
  reciprocal rank.

If the database has no embeddings, or the model can't be loaded, search falls
back to keyword and says so.

**The model** runs on your laptop: `BAAI/bge-small-en-v1.5` through fastembed
(ONNX Runtime on the CPU, no PyTorch). `build` downloads it (about 65 MB) into
`cache/models/` the first time and embeds every passage, which takes a few
minutes once. The download uses the same connection as `designer fetch` (your
Mac's certificate store, then the system `curl` if Python is refused). If both
fail, the build says why and goes on with keyword search; then:

```bash
uv run designer models --check          # download the model now, and test it, showing any error in full
uv run designer models --embed-urls     # or: the model's 5 file URLs, to download in a browser
uv run designer models --embed-import ~/Downloads   # copy them into cache/models/
uv run designer build --offline         # embed (vectors are cached, so this is the only slow one)
```

If your network sends huggingface.co to a Hugging Face mirror, `--check`
names it: set `HF_ENDPOINT` to that mirror and `HF_TOKEN` to an
access token from it (in `.env`). The import finds the files by checksum, so a
browser's renaming (`config (1).json`) doesn't matter.

**A model of your choice.** If you may only use certain models, name one: any sentence-transformers model runs from its own published
weights (PyTorch, installed by `uv run`; on a Mac it uses the Apple GPU).
Tested with `Qwen/Qwen3-Embedding-0.6B` (1.2 GB) and `google/embeddinggemma-2`
(1.5 GB), each with its own query and document prompts:

```bash
# in .env
DESIGNER_EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B
# and, if huggingface.co goes to a mirror for you:
HF_ENDPOINT=https://<that mirror>
HF_TOKEN=<an access token from it>
# or, if you already have the model's folder, nothing is downloaded:
DESIGNER_EMBED_MODEL_PATH=~/models/Qwen3-Embedding-0.6B
```

then `uv run designer models --check` (downloads it once, every file checked
against the size and SHA-256 the hub lists, and tests it) and
`uv run designer build`. These models are 10 to 20 times bigger than bge-small,
so the first embedding of the ~16,000 passages is the slow step: the build
prints progress and time left, saves as it goes, and carries on where it
stopped if you run it again. After that it is cached like any other model.

How they compare, by meaning alone, on the 22 eval questions: each model
re-ranked the same 1,568 candidates (the pooled top 40 of keyword, semantic and
hybrid search with bge-small), 2026-12-17:

| | hit@1 | hit@5 | MRR@10 | P@10 |
|---|---|---|---|---|
| bge-small (default) | 77% | 91% | 0.85 | 67% |
| embeddinggemma-2 | 68% | 95% | 0.79 | 64% |
| Qwen3-Embedding-0.6B | 64% | 95% | 0.77 | 66% |

One question is 4.5 points, so these are level: use whichever you are allowed.
The pool came from bge-small's own search, which may flatter it a little.

After that, vectors are cached in `cache/embeddings.duckdb` by text, so a
rebuild embeds only what changed (a rebuild from the cache took 85 seconds
here). It all works offline, and `build --offline` never downloads.
To use another model, or your gateway, Ollama or LM Studio through an
OpenAI-compatible `/embeddings` endpoint, set `DESIGNER_EMBED_*` (see
`.env.example`). `DESIGNER_EMBED_MODEL=none` turns it off.

**How well it works.** `uv run designer eval search` asks 22 questions worded
as a scientist would ask them and checks each mode's top 10 against what a
relevant passage must say (`src/endpoint_designer/assets/search_questions.json`;
the relevance rules are Claude's judgement after reading the pooled results).
On the full build (both indications, no FDA review PDFs), 2026-12-17:

| | hit@1 | hit@5 | MRR@10 | P@10 |
|---|---|---|---|---|
| before: keyword, quoted passages only | 36% | 55% | 0.44 | 27% |
| keyword, all passages | 68% | 77% | 0.75 | 58% |
| semantic, bge-small (default) | 73% | 96% | 0.82 | 63% |
| hybrid, bge-small | 77% | 86% | 0.81 | 65% |
| semantic, bge-base | 77% | 91% | 0.82 | 68% |
| hybrid, bge-base | 82% | 96% | 0.86 | 66% |

hit@5 is the share of questions with a relevant passage in the top five.
Most of the gain is the full text: before it, about half the questions had no
answer in the database to find. Search by meaning then finds what keyword
misses when the wording differs (the eye-inflammation and stopping-treatment
questions: keyword had nothing relevant in its top 10 or found it at rank 10;
semantic at rank 1 and 2). Keyword still wins on exact terms, and hybrid is
the best first hit. With 22 questions, one question is 4.5 points, so the
differences between the embedding rows are within noise; bge-base takes about
three times as long to embed and is not the default. One question (baricitinib's
"size of benefit in eczema") defeats every mode.

## Publications and products in development

Products in development are tracked before they have a label, so `build` reads
PubMed abstracts as well. It finds them by each trial's NCT id and by drug and
indication, then reads every abstract that reports a trial's own results.
Reviews and post hoc, pooled or extension analyses are kept as publications,
but their numbers are not read. Each arm's number is placed on the same trial,
arm and registered endpoint as the label and registry numbers, with the
abstract sentence as its quote. It is graded `publication`, below the label,
the SmPC and the registry.

```
$ uv run designer trial OBERON
  primary Annualized rate of moderate to severe COPD exacerbations in participants who are former smokers.
  source         arm             value    n    passage
  Publication    placebo          1.90         e57ef7b682710664
  Publication    tozorakimab      1.34         e57ef7b682710664
  secondary Annualized rate of moderate to severe COPD exacerbations in former or current smokers.
  Publication    placebo          2.00         f53b5e224b28d87e
  Publication    tozorakimab      1.41         f53b5e224b28d87e
  publications: 2 (1 read for results); results paper PMID 42708515: Tozorakimab to Prevent COPD Exacerbations.
```

Products in development have no label and no EU authorisation. `precedent`,
`trace`, the MCP server and the graph say where each one stands instead (for
example "phase 3; OBERON and TITANIA met their primary endpoint (2026)"), and
the graph draws them hollow. `scope.py` records each status with the date it
was checked.

With no model configured, a rules baseline reads the abstracts. It handles
"138 [42%] of 326 patients on 300 mg rocatinlimab", lists ending in
"respectively", two trials in one sentence, and "former smokers" and
treatment-policy analyses, which it keeps apart from the main result. It never
reads a difference, ratio, CI or p-value as an arm's result. If a number's
trial or arm is ambiguous, the number is dropped. With a model configured
(`DESIGNER_LLM_*`), the model reads the abstracts instead. Either way, a number
is kept only if its sentence is in the abstract word for word and the number
is in that sentence.

`check` scores publication numbers the same way it scores label numbers,
wherever ClinicalTrials.gov has results for the same trial. In today's build,
all 31 such numbers agree. Of 103 numbers read, 54 sit on a registered
endpoint. The rest stay on their trial and arm (see `trial --json`), mostly
because the abstract names an endpoint the registry does not list (vIGA-AD
where the registry says IGA, DLQI) or one that fits two registered endpoints.

## The graph view: the precedent atlas

`uv run designer graph` writes one HTML file, the precedent atlas, that opens
in any browser with no network and no server: Cytoscape.js and the fonts are
inlined, and so is every quoted passage the page shows. Give it a product, a
trial, an endpoint concept or an indication to centre on (`graph dupilumab`,
`graph "SOLO 1"`, `graph IGA`, `graph copd`), or nothing for the whole
database.

Each page records how it was drawn, so `designer build` draws it again after
every build and it never falls behind the database. A page drawn before this
was recorded is named in the build's log: draw it once more with
`designer graph` and later builds keep it up to date.

![The precedent atlas: atopic dermatitis as a network](docs/graph-network.png)

- **Three views of the same graph.** *Network* lays it out by its links.
  *Strata* puts indications, regulator decisions, products, journal abstracts,
  trials, endpoint concepts and regulator comments in columns, left to right.
  *Matrix* shows products by endpoint concept: a filled dot is a primary
  endpoint (bigger: more trials), a ring a secondary one, a dashed pink ring a
  concept whose only numbers come from an abstract.
- **Regulator standing on every product.** The inner ring says the FDA approved
  it in the indication on screen, the outer ring that the EU authorised it; a
  dashed red ring is a withdrawn EU application. Products in development are
  drawn hollow and dashed.
- **Evidence grade on every line.** A line from a trial to an endpoint concept
  is solid for a primary endpoint and dashed for a secondary one. It is drawn
  hollow and pink when its only numbers come from a journal abstract
  (pre-regulatory), and dotted when the trial has registered the endpoint but
  reported nothing yet.
- **Down to the quote.** Click anything for its details on the right. An
  endpoint shows every number for it as dots per arm, coloured by source (FDA
  label, EU SmPC, ClinicalTrials.gov, abstract), then a table: open a row for
  the passage the number was read from, with its passage id. The id button
  copies `uv run designer passage <id>`. A regulator comment shows its whole
  paragraph with the quoted sentence marked.
- **Search and filters.** Press `/` to search products, trials, endpoint
  concepts, decisions and the text of every quoted passage. The left rail
  filters by indication, kind of node, primary or secondary endpoints,
  evidence grade, FDA or EMA, products in development and comment stance.
- **Light and dark**, a full-window canvas (`W`), arms on demand (double-click
  a trial) and links that reopen the same selection (the address ends in
  `#trial:NCT…`).

Secondary endpoints are always in the file, behind the *+ Secondary* switch;
`--secondary` only turns it on when the page opens.

![Products by endpoint concept, with FDA and EMA standing](docs/graph-matrix.png)

## Regulator comments and models

`build` also reads what regulators wrote about endpoints: the EMA assessment
reports named in the scope (fetched with everything else) and, on your laptop,
the FDA reviews in `cache/fda/` (see below). Each comment keeps the regulator's
stance (accepted, concern, requested change, neutral), the trial and
measurement it is about, and a quote that must appear word for word in the
page it cites, or it is dropped.

```bash
uv run designer comments dupilumab                  # every comment on one product's endpoints
uv run designer comments --measurement IGA --stance concern
uv run designer precedent IGA --primary             # ends with what regulators said about IGA
```

With no model configured, a rules baseline finds the sentences where the CHMP
or FDA judges an endpoint. A model finds more, and better. Models are set with
environment variables, or a `.env` file in the repo folder (gitignored), all
prefixed `DESIGNER_`. [`.env.example`](.env.example) has a
ready-to-fill block for each setup: the Apple on-device model, Anthropic, your
gateway, and Ollama or LM Studio. Copy it and uncomment one block:

```bash
cp .env.example .env
uv run designer models            # which model each role will use
```

There are two roles. **Triage** is a yes/no on each candidate passage of an
assessment report: does the regulator judge an endpoint here? **Extract**
reads the comment (stance, quote, measurement) and the per-arm results in
abstracts. Each role can use a different model.

### Try the Apple on-device model (triage)

Apple's on-device Foundation Model has a context of 4,096 tokens, or 8,192 for
AFM 3 Core Advanced on newer Macs. Either fits triage: each prompt is one
passage of at most 2,500 characters, and the answer is one word. Extraction
stays on the rules baseline.

1. Have a server for the model. macOS 27 has one built in: accept Apple's
   licence once with `sudo fm license`. It is `fm serve`, which listens on
   `127.0.0.1:1976`, and the model is called `system`. On macOS 26, use a
   wrapper such as [afm](https://github.com/scouzi1966/maclocal-api) instead
   (`brew install afm`; port 9999, model `foundation`). You don't need to
   start either one: see [the server starts itself](#the-server-starts-itself)
   below.
2. In `.env`, uncomment the macOS 27 lines of block A:
   ```bash
   DESIGNER_LLM_MODEL_TRIAGE=system
   DESIGNER_LLM_TRIAGE_BASE_URL=http://127.0.0.1:1976/v1
   ```
3. Check that it answers:
   ```bash
   uv run designer models --check
   ```
   This sends two short passages with known answers, one regulator judgement
   and one that isn't. For each, it prints `right` or `wrong` and how long the
   answer took. It exits 1 if the model can't be reached or answers wrong. If
   `fm serve --help` shows a different port on your Mac, change the URL to
   match.
4. Run the step:
   ```bash
   uv run designer build
   ```
   Don't add `--offline`, which makes no model calls. Regulator comments now
   go through triage. Each of the rules baseline's candidate passages (57 from
   the EMA reports, plus your FDA reviews) is put to the Apple model, and the
   ones it says hold no judgement on an endpoint are set aside. The build log
   ends with `triage (system via openai at 127.0.0.1:1976) set aside N of M
   candidate passages`. `uv run designer comments` lists what was kept. Every
   answer is cached, so a second build makes no calls.

#### The server starts itself

When a role's model is on this machine and nothing answers at its URL,
`build`, `models --check` and `eval extract` start the server themselves at
their first model call, wait until it answers, and stop it when they finish.
The log says so (`starting afm for localhost:9999`, then `afm answers at
localhost:9999 (2.1 s)` and `stopped afm`). Designer knows the Apple model's
two servers: `fm serve` for port 1976 (macOS 27), and `afm` for model
`foundation` or port 9999 (macOS 26). `uv run designer models` shows which one it would
start for each role.

* A server you started yourself is used as it is and left running.
* A build whose answers are all cached, or `build --offline`, starts nothing.
* If the server isn't installed, the log says how to install it, and that
  role's calls are skipped, which for triage means every passage is kept.
* To start something else, name the command, with `{port}` for the URL's
  port: `DESIGNER_LLM_SERVE="ollama serve"` or
  `DESIGNER_LLM_SERVE="afm --port {port}"`.
* To start it yourself every time: `DESIGNER_LLM_SERVE=off`.
* Each setting also works for one role (`DESIGNER_LLM_TRIAGE_SERVE=off`). A
  slow first load can be given longer than 90 seconds with
  `DESIGNER_LLM_SERVE_TIMEOUT=180`.

The client sends `"stream": false`, because `fm serve` streams by default. If
a server rejects the forced tool call, the client asks again without it and
reads the JSON from the reply's text.

Triage only ever removes passages. A failed call or a missing answer keeps
the passage, so triage can't make the output wrong, only shorter. Settings
for triage alone never switch extraction to a model, even if
`ANTHROPIC_API_KEY` is set in your shell. To add Claude for extraction, fill
in block B as well. The Apple model then screens passages on the laptop, and
Claude reads only the ones it keeps.

Every answer is cached in `cache/llm/`, so a rebuild costs nothing, and
`build --offline` makes no model calls at all. `build --model rules` forces
the baseline.

Before trusting a model on prose, score it on tables whose answers are known:

```bash
uv run designer eval extract --model qwen3:14b --limit 5
```

It shows the model each US label table as plain text and scores the values it
reads back against the parser's (recall, precision, and how many it quoted
verbatim).

### What a run costs, and a cap on it

Before a paid run, count what it would send:

```bash
uv run designer build --estimate --budget 50
```

This goes through the whole build without calling the model or touching
`precedent.duckdb`, and prints, per role, how many calls are not yet answered
in the cache, their input tokens (estimated from the text), the most output
they could use (each call's limit), and the cost: likely, and at most if every
reply used its whole limit. It exits 3 when the likely cost doesn't fit the
budget. The likely figure assumes replies use half their limit until it has
seen this model work: after a run, it uses the share the model really used.

Then run it with the cap:

```bash
uv run designer build --budget 50          # or DESIGNER_LLM_BUDGET_USD=50 in .env
```

Every call prints one line, with its tokens against the limit and the run's
spend so far:

```
model extract #12  in 2,431  out 640 of 800 (thinking 512)  80%  stop tool_calls  $0.0123  run $4.56 of $50.00
```

`LIMIT` marks a reply that used its whole limit, `near limit` one past 90%.
Before each call, the run sets aside that call's worst case (prompt plus full
limit), so it stops before it could pass the budget, not after: then it makes
no more calls, finishes the database from the answers it has, says why, and
exits 3. Answers are cached, so running it again (with a new budget) pays only
for the rest. The totals per role are printed at the end, and every call is
written to `cache/usage/<time>.jsonl`. `--quiet-calls` keeps only the totals.

Prices are known for Claude models. For any other hosted model, set them from
your provider's price list, in USD per million tokens, or a budget is refused:

```bash
DESIGNER_LLM_PRICE_INPUT=0.60
DESIGNER_LLM_PRICE_OUTPUT=2.20
```

A gateway that puts the call's `cost` in its usage (OpenRouter does) is taken
at its word, and a model on this machine costs nothing.

**Thinking models.** Some models think before they answer, and that thinking
counts against the same output limit. The limits here are sized for the answer
alone (100 tokens for a triage yes/no, 800 for a comment, 3,000 for an
abstract's results), so a thinking model can spend all of it thinking and
never answer: the call fails, and is billed. The log line shows it
(`out 100 of 100 (thinking 100)  LIMIT  stop length`), and a role whose first
5 calls all run out is stopped rather than left to spend. Two settings fix it:

```bash
DESIGNER_LLM_THINKING=off     # ask the server to answer without thinking
DESIGNER_LLM_THINKING=4000    # or give every call 4,000 more tokens to think in
```

`off` sends `chat_template_kwargs: {enable_thinking: false}` (vLLM and SGLang
serving Qwen3, GLM and their relatives) and `thinking: {type: disabled}`
(hosted GLM APIs), and to a server on this machine also `reasoning_effort:
none` (Ollama); a server that refuses them is asked again without. On
Anthropic's API it asks for low effort. Each setting also works per role
(`DESIGNER_LLM_TRIAGE_THINKING=off`). `uv run designer models --check` shows
the tokens of its two test calls, which is the cheapest way to see whether a
model thinks.

## Getting the FDA review PDFs (on your laptop)

`uv run designer fetch` doesn't get these. FDA blocks cloud machines from
`www.accessdata.fda.gov`, so they are fetched with their own script, on a
laptop, and kept in `cache/fda/`. Re-run it after `git pull` when the list in
`scripts/fda_review_urls.tsv` changes; it only downloads what is new. You need only
[uv](https://docs.astral.sh/uv/); it installs everything the script uses.

```bash
# 1. once: install uv (skip if `uv --version` already works)
curl -LsSf https://astral.sh/uv/install.sh | sh          # or: brew install uv

# 2. get the repo (or `git pull` in an existing checkout)
git clone https://github.com/cashew-nut/endpoint-designer.git
cd endpoint-designer

# 3. see what it will download (nothing is fetched)
uv run scripts/fetch_fda_reviews.py --dry-run

# 4. download (about 23 documents plus the PDFs each review page links to;
#    3 seconds between requests, so allow a few minutes)
uv run scripts/fetch_fda_reviews.py
```

The files land in `cache/fda/<application>/`, with `cache/fda/manifest.json`
recording each URL, checksum and fetch time. Re-running skips what is already
there, so an interrupted run just needs running again. `--only copd` or
`--only atopic_dermatitis` limits it to one indication.

**If it fails:**

* *Make sure you have the latest script.* After a change is merged on GitHub,
  run `git pull` in your checkout; the first line the script prints should be
  `TLS: Python, verifying with the operating system's certificate store`.
* *"unable to get local issuer certificate"* / `CERTIFICATE_VERIFY_FAILED`:
  the script now handles this itself. When Python can't verify a certificate
  it says which host, switches to your Mac's own `curl` (which trusts what
  Safari and Chrome trust) and carries on. To go straight to curl:
  `uv run scripts/fetch_fda_reviews.py --via curl`.
* *If curl fails too*, or you'd rather not wait, download in a browser. No
  admin rights or IT needed:

  ```bash
  uv run scripts/fetch_fda_reviews.py --urls                 # prints every URL to open
  # open each one, save the PDFs (a "contents page" links several: save each)
  uv run scripts/fetch_fda_reviews.py --import ~/Downloads   # files them into cache/fda/
  ```

  `--import` recognises FDA's files by the application number at the start
  of each file name (`761055Orig1s000MedR.pdf`) and ignores anything else in
  the folder.
* *"FDA served its bot-detection page"*: FDA is refusing your network for now.
  Wait and re-run, try another network, or use the browser route above.
