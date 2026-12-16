# endpoint-designer

Regulatory precedent for clinical endpoints, as a local knowledge graph.

Pick an indication and a candidate endpoint; get back the trials that used it,
what they reported, whether the FDA or EMA accepted it (and cited it in the
label or SmPC), what the regulator said about it, and the quoted source for
every fact. Built ahead of time from ClinicalTrials.gov, openFDA, DailyMed,
EMA and PubMed into one DuckDB file; nothing is crawled at question time.

Endpoints are conformed with the vocabulary and engine from
[clinical-study-endpoint-knowledge-base](https://github.com/cashew-nut/clinical-study-endpoint-knowledge-base).

**Status:** plan, plus the FDA download script. See [`docs/PLAN.md`](docs/PLAN.md). The pilot scope is
atopic dermatitis, worked through Dupixent's SOLO 1 and SOLO 2, then COPD.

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

* *"unable to get local issuer certificate"* / `CERTIFICATE_VERIFY_FAILED`:
  run it with `uv run` as above, not `python3`. The script then verifies TLS
  against your Mac's own certificate store (via `truststore`), which also
  covers a corporate network that re-signs HTTPS. Plain `python3` from
  python.org has no certificates of its own.
* *"FDA served its bot-detection page"*: FDA is refusing your network for now.
  Wait and re-run, try another network, or open the URL it printed in a
  browser and save the PDF into the folder it names.
