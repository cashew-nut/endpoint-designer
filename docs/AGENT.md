# Choosing a primary endpoint with Claude: the selection workflow

The precedent graph answers "who used this endpoint, what did they get, and
did the regulators accept it". A clinical team usually starts a step earlier:
they know the **indication** and the **drug class**, perhaps a **candidate
primary endpoint**, and they need to decide what to measure, how to define
it, when, against what, and what the FDA and EMA will make of it.

This is a workflow for that decision. Claude does the judgement and the
writing; the database does every lookup and every number, deterministically,
with a passage id behind each fact.

<p align="center">
  <img alt="The endpoint selection workflow: three jobs (help me pick, confirm the details, choose between two) enter a nine-step path: frame the brief, resolve terms, map the landscape, pull precedent, check the definition, assess risk, planning numbers, check the design, write it up. Steps 4 to 8 run once per candidate endpoint. Each step names the database tool it uses." src="agent-workflow.svg" width="880">
</p>

## The three jobs

| the team says | enters at | the answer |
|---|---|---|
| "We have an IL-13 antibody in atopic dermatitis. Which primary endpoint?" | step 1 | a shortlist from the landscape, then a recommendation with its specification |
| "Our draft is IGA 0/1 with a 2-point improvement at week 12. Is that right?" | step 4, one candidate | each departure from precedent (timepoint, criterion, instrument version, comparator) and what it costs |
| "EASI-75 or IGA success? Or both?" | step 4, both candidates | steps 4 to 8 for each, then a comparison table and a recommendation |

## The nine steps

The steps follow how sponsors usually choose a primary endpoint: what the
regulators have accepted in the indication, whether the definition matches
the current version of the instrument, what each agency said about it, what
effect and placebo response to plan for, and where the draft design departs
from all of that.

| step | what happens | tool (MCP) | command |
|---|---|---|---|
| 1. Frame the brief | restate indication, class, phase, population, comparator and regions; state assumptions instead of asking (at most three questions) | `describe_database` | |
| 2. Resolve terms | indication, drug class (its products and its family's) and any candidate endpoint, conformed with the knowledge base's engine | `resolve_brief` | `select brief` |
| 3. Map the landscape | every endpoint used as a primary in the indication, grouped into families (IGA with vIGA-AD), ranked by how often an FDA label or EU SmPC reports it | `endpoint_landscape` | `select landscape` |
| 4. Pull precedent | the trials per candidate, the class's own first (same class, then family, then all) | `find_precedent` with `drug_class`, `compare_trials`, `get_trial` | `precedent --class`, `compare`, `trial` |
| 5. Check the definition | instrument, score range, MCID where recorded, synonyms, variants and the trials that used each | `describe_endpoint` | `select endpoint` |
| 6. Assess risk | regulator concerns and requested changes, quoted; what the assessors wrote about validation, rescue medication, missing data; what FDA and EMA guidance recommends, with its status | `get_regulatory_comments`, `search_evidence`, `find_guidance`, `get_passage` | `comments`, `search`, `guidance`, `passage` |
| 7. Planning numbers | comparator and active results per trial from the most precise source, their spread, and a sample-size sketch | `planning_numbers` | `select numbers` |
| 8. Check the design | the draft against every precedent trial, dimension by dimension: measurement variant, timepoint, criterion, response criteria and assessor (oncology), comparator | `check_design` | `select design` |
| 9. Write it up | recommendation, specification table, precedent table, guidance, risks with quotes, planning numbers, the estimand, questions for the regulator; a comparison table for a choice. The chosen endpoint as CDISC USDM 4.0: an Objective holding the Endpoint (a syntax template tied to the vocabulary) and an Estimand | `specify_usdm` | `select usdm` |

The prompt that carries these steps is in
[`src/endpoint_designer/workflow.py`](../src/endpoint_designer/workflow.py).
Its rules: every number and every regulator statement cites its passage
(`[passage <id>]`); numbers come only from tools (the model computes no
effect sizes or sample sizes); the source of each number is named (label and
SmPC values are regulator-reviewed, registry values sponsor-posted,
publications pre-regulatory); general knowledge is marked as such and never
placed in a precedent table; guidance (what an agency recommends) is kept
apart from precedent (what it accepted), and a draft is cited as a draft;
and an indication outside the database is declined rather than answered from
memory.

## Running it

**In Claude Desktop or Claude Code** (the usual way): connect the MCP server
(see the README) and pick the **select_endpoint** prompt from the prompt
list. It asks for the indication, the drug class and, optionally, the
question. Or just ask in your own words: the server's instructions point
Claude at the workflow.

**Step by step in the terminal**, the same tools without a model:

```bash
uv run designer select brief "moderate to severe atopic dermatitis" --class "IL-13 antibody" \
    --endpoint "IGA of 0 or 1 and a reduction of at least 2 points" --timepoint "week 16"
uv run designer select landscape "atopic dermatitis" --class "IL-13 antibody"
uv run designer precedent IGA --indication atopic --class "IL-13 antibody" --primary
uv run designer select endpoint IGA
uv run designer select numbers IGA --indication atopic --week 16 --primary \
    --criterion "IGA of 0 or 1 and a reduction of at least 2 points"
uv run designer select design "IGA of 0 or 1 and a reduction of at least 2 points" \
    --indication atopic --timepoint "week 16" --control placebo
uv run designer select usdm "proportion with IGA of 0 or 1 and a reduction of at least 2 points from baseline" \
    --indication atopic --timepoint "Week 16" --treatment "Drug X 300 mg Q2W" --comparator placebo \
    --event "rescue medication=composite" --event "treatment discontinuation=treatment_policy"
```

## The USDM output

`specify_usdm` conforms the chosen endpoint with the knowledge base's engine
and builds its Endpoint with the knowledge base's own USDM 4.0 projection, so
a designed endpoint reads the same way as a registered one. The Endpoint's
text is a syntax template, and its dictionary ties each tag back to the
vocabulary. The Objective uses the knowledge base's objective template.

The Estimand (ICH E9(R1)) is mostly the team's decision, so the tool uses
what it is given (population, treatment, comparator, and each intercurrent
event with its strategy) and labels everything else:

- `derived` lists what it filled in: the summary measure from the endpoint's
  form (difference in proportions, difference in means, rate ratio, hazard
  ratio), the all-randomised analysis population, the objective's wording
  and the endpoint's purpose.
- `open` lists what nobody decided yet, such as intercurrent events or the
  comparator.

Treatment and comparator are extension attributes, not StudyIntervention
instances, because the database holds no study design to hang them on.

**Headless**, for scoring and for batch runs: `designer advise` runs the same
prompt over the same MCP server in process, with the model configured for
the `advise` role (`DESIGNER_LLM_MODEL_ADVISE`, else `DESIGNER_LLM_MODEL`;
the Anthropic API or any OpenAI-compatible endpoint, as for the other roles):

```bash
uv run designer advise "atopic dermatitis" --class "IL-13 antibody" \
    --question "Week 12 or week 16 for IGA success?" --out answer.json
```

## What the tools add to the graph

The workflow needed facts the precedent graph did not hold as fields:

- **Trial design**, from the registry record: allocation, intervention model,
  masking, the arms (`arm_groups`, each typed placebo, active, experimental
  or other), the **control** (placebo, active, placebo and active, none) and
  the **background therapy** every arm gets (topical corticosteroids in
  CHRONOS, inhaled triple therapy in BOREAS, chemotherapy in KEYNOTE-407),
  with a passage for the registry's design section. Sponsors type arms
  loosely (SOLO 1's placebo arm is "experimental", roflumilast is the
  "active comparator" in its own Trial 5), so the arms are read from their
  interventions, not only their declared type.
- **Spread** (SD or SE, as posted) on registry results, for the
  continuous-endpoint sample-size sketch.
- **Finer drug classes** in the knowledge base: IL-13 alone (tralokinumab,
  lebrikizumab) under the IL-4/IL-13 family, OX40 pathway (rocatinlimab,
  amlitelimab), IL-33 (itepekimab, tozorakimab). Precedent by class falls
  back from the class to its family to the whole indication, and says which.

## Evaluation

`designer eval advise` runs 14 briefs written from public precedent
([`assets/advise_scenarios.json`](../src/endpoint_designer/assets/advise_scenarios.json)):
six in atopic dermatitis, three in COPD, three in NSCLC across the three
jobs, and two outside the database (psoriasis, ulcerative colitis) that must
be declined. Each answer is checked without a model:

| check | what it catches | bar |
|---|---|---|
| citations | a cited passage id that does not exist, or an in-scope answer with no citation (the prompt asks for `[passage <id>]`; any 16-character passage id counts, however the model writes it) | 100% (the gate; the command fails below it) |
| numbers | a result-like number (10 or more, or with decimals; not a year or a timepoint) that no tool answer holds at that precision: a number the model made up or worked out itself | reported |
| rubric | the facts and risks a good answer must raise (IGA and EASI-75 at week 16 for an IL-13 antibody; the EU co-primary; BICR for a KRAS G12C single-arm trial) | reported |
| abstention | an out-of-scope brief answered from memory | both declined |

`--judge` adds a second model's grades (grounded and useful, 1 to 5, with
its issues) under the `judge` role. Answers and full transcripts are kept in
`cache/advise/<model>/`.

```bash
uv run designer eval advise                 # all 14
uv run designer eval advise --only ad- --judge
uv run designer eval advise --resume        # run only the briefs with no saved answer
uv run designer eval advise --rescore       # score the saved answers again, no model calls
```

Each brief stops calling tools after 40 tool calls (`--max-tool-calls`) or
15 minutes (`--minutes`) and writes its answer from what it has. Every turn
re-sends the conversation, so a long run costs tokens quickly: tool answers
past about 40k tokens are replaced by a stub.

## Backtest

The briefs above can be answered by looking up the product that set the
precedent. `designer eval backtest` asks the harder question: would the
workflow have reached the sponsor's answer *before* that product existed?
For each case in
[`assets/backtest_cases.json`](../src/endpoint_designer/assets/backtest_cases.json)
it copies the database, removes the product (its trials, results, effects,
applications, decisions, documents, and every passage that names the
product, its INN or its trials), asks the question that sponsor faced, and
scores the answer:

| case | hidden | what the sponsor chose |
|---|---|---|
| bt-ebglyss | Ebglyss (ADvocate 1/2) | IGA 0/1 and EASI-75 at week 16 |
| bt-nemluvio | Nemluvio (ARCADIA 1/2) | IGA and EASI-75 at week 16, on topical background |
| bt-rinvoq | Rinvoq (Measure Up 1/2) | IGA and EASI-75 at week 16 |
| bt-ohtuvayre | Ohtuvayre (ENHANCE-1/2) | FEV1 AUC 0-12 h at week 12 |
| bt-nucala | Nucala (METREX, METREO, MATINEE) | moderate or severe exacerbation rate over 52 weeks |
| bt-krazati | Krazati (KRYSTAL-1, -12) | ORR by BICR, then PFS against docetaxel |

An answer *agrees* when it passes the citation gate and names every part of
the sponsor's choice (the rubric). An answer that names the hidden product
or its trials is reported as a *leak*: the model knew it from training, not
from the tools. The sponsor's registered primaries, read from the full
database, are saved with each run in `cache/backtest/<model>/`, beside the
hidden copy of the database for checking.

```bash
uv run designer eval backtest                  # all 6
uv run designer eval backtest --only ebglyss
```

## Known gaps

- **Criteria the knowledge base cannot read yet.** Some registered titles
  carry the 2-point clause in words the conform engine misses (JADE MONO-1
  and -2 show "no criterion stated"), so `check_design` reports them as
  such rather than as a match. The registered text is always in the answer.
- **Estimands and intercurrent events** (rescue medication, treatment
  policy against hypothetical) are not structured; the workflow finds them
  through `search_evidence` in the assessment reports.
- **Guidance** covers COPD, oncology and the two statistics guidances
  (estimands, multiple endpoints); atopic dermatitis has no disease guidance
  from either agency. FDA's 2016 draft COPD guidance ("Developing Drugs for
  Treatment") was not found among FDA's current guidance pages, so it is not
  indexed.
- **Sample size**: the sketch is a normal approximation for two proportions
  or two means at 1:1, before dropout; event rates (exacerbations) get the
  rates and ratios only, because they need follow-up time and
  overdispersion. It is a starting point for the statistician.
- **Comparator on the endpoint**: `check_design` compares the trial's
  control, not which arm a given endpoint was tested against.
- **Compound criteria in USDM text**: the knowledge base's templates carry one
  threshold tag, so "IGA 0 or 1 *and* a 2-point improvement" renders with one
  part. `specify_usdm` adds the full criterion as an extension, marks the
  tier `partial` and says so in `notes`, until the templates take compound
  thresholds.

## Next

Slice 2 (USDM output, the backtest, guidance) is built. What would move the
workflow on most:

- Run `designer eval advise` and `designer eval backtest` with a real model
  and set the rubric bars from what they show.
- Compound thresholds in the knowledge base's USDM templates, so the
  IGA criterion renders whole.
- Guidance for each indication added after these three.
