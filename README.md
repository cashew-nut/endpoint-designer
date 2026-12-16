# endpoint-designer

Regulatory precedent for clinical endpoints, as a local knowledge graph.

Pick an indication and a candidate endpoint; get back the trials that used it,
what they reported, whether the FDA or EMA accepted it (and cited it in the
label or SmPC), what the regulator said about it, and the quoted source for
every fact. Built ahead of time from ClinicalTrials.gov, openFDA, DailyMed,
EMA and PubMed into one DuckDB file; nothing is crawled at question time.

Endpoints are conformed with the vocabulary and engine from
[clinical-study-endpoint-knowledge-base](https://github.com/cashew-nut/clinical-study-endpoint-knowledge-base).

**Status:** milestone M1 of [`docs/PLAN.md`](docs/PLAN.md): the Dupixent
atopic dermatitis slice builds end to end. The pilot scope is atopic
dermatitis, then COPD.

## Build and query the graph

You need only [uv](https://docs.astral.sh/uv/) (`brew install uv`). It
installs Python packages, including the knowledge base's endpoint vocabulary,
from the lockfile the first time you run anything.

```bash
uv run designer build                 # fetch what is missing into cache/, then build precedent.duckdb
uv run designer trace dupilumab       # decisions -> cited trials -> primary endpoints -> results, with sources
uv run designer trace dupilumab --secondary --json   # everything, as JSON
uv run designer check                 # every label number beside the registry's, for the same endpoint and arm
```

`build` is the only command that uses the network, and only for what isn't
cached yet; `uv run designer build --offline` rebuilds from `cache/` alone.
The first build takes about 20 seconds. Excerpt of `trace`:

```
Regulatory decisions
  FDA BLA761055  approval ORIG 1  2017-03-28 · Atopic dermatitis (adults)
  EMA EMEA/H/C/004390  marketing authorisation  2017-09-26
  FDA BLA761055  efficacy supplement SUPPL 12  2019-03-11 · Atopic dermatitis (adolescents 12 to 17 years)

SOLO 1 NCT02277743  PHASE3  N=671
  label cites: "… three randomized, double-blind, placebo-controlled trials (SOLO 1 (NCT02277743), SOLO …"
  primary Percentage of Participants With Investigator's Global Assessment (IGA) Score of "0" or "1"
          and Reduction From Baseline of ≥2 Points at Week 16  [Week 16]
    conformed: physicians_global_assessment_skin · not_stated · decrease_is_better
  source                arm                     value      n    where
  ClinicalTrials.gov    Placebo                  10.3    224    resultsSection.outcomeMeasuresModule…
  ClinicalTrials.gov    Dupilumab 300 mg q2w     37.9    224    resultsSection.outcomeMeasuresModule…
  ClinicalTrials.gov    Dupilumab 300 mg qw      37.2    223    resultsSection.outcomeMeasuresModule…
  FDA label             Placebo                   10%    224    Table 18 · row 'IGA 0 or 1' · column 'SOLO 1 / Placebo'
  FDA label             Dupilumab 300 mg q2w      38%    224    Table 18 · row 'IGA 0 or 1' · column 'SOLO 1 / DUPIXENT…
  publications: 19; results paper PMID 27690741: Two Phase 3 Trials of Dupilumab versus Placebo in Atopic Dermatitis.
```

The `conformed:` line is the knowledge base's engine as it stands: it gets the
measurement and timepoint right and not yet the responder form or direction,
which is milestone M2 in the plan.

Run the tests with `uv run pytest` (offline, against recorded payloads in
`tests/fixtures/`).

## Getting the FDA review PDFs (on your laptop)

FDA blocks cloud machines from `www.accessdata.fda.gov`, so these are fetched
once on a laptop and kept in `cache/fda/`. You need only
[uv](https://docs.astral.sh/uv/); it installs everything the script uses.

```bash
# 1. once: install uv (skip if `uv --version` already works)
curl -LsSf https://astral.sh/uv/install.sh | sh          # or: brew install uv

# 2. get the repo (or `git pull` in an existing checkout)
git clone https://github.com/cashew-nut/endpoint-designer.git
cd endpoint-designer

# 3. see what it will download (nothing is fetched)
uv run scripts/fetch_fda_reviews.py --dry-run

# 4. download (about 22 documents plus the PDFs each review page links to;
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
