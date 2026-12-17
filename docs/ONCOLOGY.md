# Oncology: the NSCLC pilot

> **Status:** O0 to O5 built (2026-12-17). Luke approved the plan on 2026-12-17
> ("Build it"); the review copy of this plan is a Claude Doc in the project.
> Facts below were checked on 2026-12-17 against the sources named beside
> them.

Oncology fits the pipeline the immunology indications use (cached public
sources, a quoted passage behind every fact, endpoints conformed by the
knowledge base), but it breaks three of its assumptions:

1. **A result is one number per arm.** Oncology's headline result compares
   arms: a hazard ratio with its CI and p-value, events and a median per arm,
   often from an interim analysis that a later data cut replaces.
2. **An indication is one label.** An oncology indication is a tumour type
   narrowed by setting, line of therapy, biomarker and combination partner.
3. **A decision is approve or refuse.** FDA accelerated approval (then
   converted or withdrawn) and EMA conditional marketing authorisation (then
   renewed or expired) have a lifecycle.

## Pilot scope: non-small cell lung cancer

Scope `nsclc` (NCIt C2926), in `scope.py`. Label sections are read with a
longer heading window (110 characters) because oncology headings name the
setting first ("Adjuvant Treatment of Early-Stage EGFR Mutation-Positive
Non-Small Cell Lung Cancer").

| Product (US / EU) | INN | FDA actions in scope | FDA standing (2026-12-17) | EMA standing (medicines report, 2026-12-17) |
|---|---|---|---|---|
| Keytruda | pembrolizumab | S8, S12, S35, S41, S47, S128, S139 | approved | authorised 2015-07-17 |
| Tagrisso | osimertinib | ORIG, S6, S8, S21, S30, S33 | approved | authorised 2016-02-01 |
| Imfinzi | durvalumab | S2, S33, S43 | approved | authorised 2018-09-21 |
| Opdivo | nivolumab | S5, S80, S82, S112, S127 | approved | authorised 2015-06-19 |
| Rybrevant | amivantamab | ORIG, S3, S5, S4 | approved | authorised 2021-12-09 |
| Lumakras / Lumykras | sotorasib | ORIG | accelerated approval 2021-05-28, open | conditional MA 2022-01-06 |
| Krazati | adagrasib | ORIG | accelerated approval 2022-12-12, open | conditional MA 2024-01-05 |
| Exkivity | mobocertinib | ORIG (NDA215310) | accelerated approval 2021-09-15, withdrawn 2024-07-15 | application withdrawn 2022-07-20 |

Each FDA action was matched to its Drugs@FDA efficacy supplement by action
date. Keytruda's S8 and S12 were approved in one letter on 2016-10-24
(first-line TPS ≥50%, KEYNOTE-024, and regular approval of the previously
treated TPS ≥1% indication, KEYNOTE-010); Drugs@FDA does not say which number
is which, so both carry both. Labels are looked up by application number: a
brand search for KEYTRUDA returns KEYTRUDA QLEX (BLA761467).

31 trials: the NCT ids each label cites in its NSCLC sections, plus the
confirmatory trials no label cites (CodeBreaK 200, KRYSTAL-12, EXCLAIM-2) and
Exkivity's phase 1/2 study.

## Data model additions

All additive: atopic dermatitis and COPD rebuild identical to `main` on every
existing column (each table's rows hashed and compared).

| Table or column | Holds |
|---|---|
| `indication.parent_id`, `setting`, `line`, `biomarker`, `combination`, `ncit_code` | a narrower indication under the tumour type: "Non-small cell lung cancer: metastatic, first line, EGFR exon 19 deletion or L858R, monotherapy". Reached by `FOR_NARROWER_INDICATION` from the FDA action that approved it; the action keeps its `FOR_INDICATION` edge to the tumour type |
| `SUPPORTED_BY` (decision → trial) | the trials an approval rests on |
| `population` | who an endpoint or result is about: the whole trial or a biomarker subgroup (O1) |
| `analysis` | a data cut: interim, primary, final, updated (O1) |
| `effect` | a comparison between arms: hazard ratio, odds ratio, difference, with CI, p-value and method (O1) |
| `obligation` | an FDA post-marketing requirement or EMA specific obligation (O4) |
| `decision.basis` | the endpoint an accelerated or conditional approval rests on (O4) |
| `endpoint.named_endpoint_id`, `event_id` | the knowledge base's named endpoint (pfs, os, dor, efs, dfs) and event; the named endpoint joins the endpoint's id only when there is one |
| `endpoint.response_criteria`, `assessor` | RECIST 1.1, iRECIST, RANO, Lugano, IMWG; BICR or investigator (O2) |
| `result.population_id`, `analysis_id`, `estimate`, `censored` | whose value, which data cut, median or landmark, censored ("14.5+") (O1) |

## New sources

| Source | Cache | Used in |
|---|---|---|
| [FDA ongoing cancer accelerated approvals](https://www.fda.gov/drugs/cancer-approvals/ongoing-cancer-accelerated-approvals) | `fda_web/ongoing_cancer_accelerated_approvals.html` | O4 |
| [FDA verified clinical benefit cancer accelerated approvals](https://www.fda.gov/drugs/cancer-approvals/verified-clinical-benefit-cancer-accelerated-approvals) | `fda_web/verified_cancer_accelerated_approvals.html` | O4 (conversions) |
| [FDA withdrawn cancer accelerated approvals](https://www.fda.gov/drugs/cancer-approvals/withdrawn-cancer-accelerated-approvals) | `fda_web/withdrawn_cancer_accelerated_approvals.html` | O4 |
| [FDA table of surrogate endpoints](https://www.fda.gov/drugs/development-resources/table-surrogate-endpoints-were-basis-drug-approval-or-licensure) | `fda_web/surrogate_endpoints.html` | O4 |
| EMA withdrawal assessment report (Exkivity) | `ema_report/` | O5 |
| EMA variation reports: Keytruda II/0011, Opdivo II/0002 | `ema_report/` | O5 |
| [FDA ODAC, 5 October 2023 (sotorasib)](https://www.fda.gov/media/172696/download): briefing document and [final summary minutes](https://www.fda.gov/media/174559/download) | `fda_odac/` | O5 |

`www.fda.gov` answers the build container, unlike `www.accessdata.fda.gov`.

## Milestones

| | Deliverable | Done when |
|---|---|---|
| O0 | additive schema; NSCLC scope with each FDA action checked; labels by application number; fetch of FDA's oncology pages | `build --scope nsclc` caches every source; AD and COPD identical to `main` |
| | *as built* | 8 products, 31 trials, 28 FDA actions with their narrower indications and supporting trials. 170 files fetched. AD and COPD tables identical to `main` on every existing column. |
| O1 | Keytruda slice: the label's statistic blocks and the registry's outcome analyses | `designer trial "KEYNOTE-024"` shows PFS HR 0.50 (0.37, 0.68) and the final OS beside the registry's values, each with analysis, population and passage |
| | *as built* | `parse/oncology.py` reads a label efficacy table as statistic blocks: per arm events, median, response rate, landmark (result rows with `estimate`, `censored`, CI only when the bounds are a CI and not a range); spanning hazard ratios, differences and p-values as `effect` rows between the product's arm and the control, the p-value joined to its comparison. Footnotes give the data cut (KEYNOTE-024: final OS medians, interim HR), headers and captions the population (KEYNOTE-042's TPS cut-points). The registry's `outcomeAnalyses` become effects too, with the cut-off date the outcome's description names. Label statistics are placed on the registered endpoint with the same named endpoint (or measurement), then the form the statistic implies, primary first, then the assessor. Real cache, NSCLC: 313 label statistics (253 placed), 55 label comparisons (54 placed), 150 registry comparisons, 56 populations (5 biomarker), 50 data cuts named. `designer trial` and the MCP `trial` tool show statistic, population and analysis, and the comparisons under each endpoint. AD and COPD tables identical to `main`. |
| O2 | knowledge base: response criteria and assessor, missing named endpoints, biomarkers, indication facets, KRAS G12C class | KEYNOTE-024's registered primary conforms to `pfs`, `time_to_event`, `longer_is_better`, RECIST 1.1, BICR |
| | *as built* | Knowledge base PR 37 (`docs/ONCOLOGY_QUALIFIERS.md` there): `response_criteria` (15, cited) and `assessor` (BICR, investigator) on conformed endpoints, efficacy rows only; `pfs2`, `mfs`, iDFS; the spelled-out RECIST name on `tumour_burden_recist`; `biomarkers.yaml`, `treatment_settings.yaml`; `kras_g12c_inhibitor`; vetoes for EGFR/eGFR, PD-L1 TC/total cholesterol, "programmed death"/vital status, LOS. The designer stores both qualifiers on oncology endpoint nodes and joins them to the node's identity (PFS by BICR and by investigator are two nodes); outside oncology they are dropped, so AD and COPD graph tables stay identical to `main`. KEYNOTE-024's primary conforms to `pfs` · `tumour_burden_recist` · `time_to_event` · `longer_is_better` · `recist_1_1` · `bicr`. NSCLC PFS rows on `disease_progression_event` fell from 21 to 18; the rest say "disease progression" without naming the criteria. |
| O3 | all eight products: labels, SmPC 5.1, registry, PubMed; `check` for medians and HRs | every label and SmPC median, HR and ORR agrees with the registry or is flagged with a reason |
| | *as built* | The statistic-block reader now serves all eight products' labels, the EU SmPC 5.1 tables (the PDF table rebuilt as rows of text, then read the same way) and PubMed abstracts (hazard ratios with CI and p, on the endpoint the sentence names, with a biomarker or "patients with ..." subgroup as the population). Placement prefers the whole-trial endpoint over its subgroup copy ("ORR by PD-L1 expression") and reads "intracranial" from the registered title only. `designer check` compares like with like (median with median, response rate with proportion, same population; event counts not compared), treats "NR" beside a registry "NA" as agreement, and adds the comparisons between arms. Every oncology difference carries a reason: not reached at one data cut, two named data cuts, the registry's matching analysis sitting on another registered endpoint (POSEIDON registers OS per experimental arm), or "unexplained". Real cache, NSCLC: label 49 of 58 agree (5 with a data-cut reason, 4 unexplained); SmPC 12 of 28 (5 reason, 11 unexplained: SmPCs often print a later cut than the registry and their footnotes are not read yet); comparisons 42 of 76 (label 21 of 26, SmPC 4 of 8, abstracts 17 of 45). AD and COPD graph tables identical to `main`. |
| O4 | accelerated and conditional approvals, obligations, conversions, withdrawals, FDA's surrogate table | `designer trace sotorasib` shows the accelerated approval on ORR and DoR, its open requirement and the EU conditional MA |
| | *as built* | `lifecycle.py`. FDA's three lists of cancer accelerated approvals (ongoing, verified, withdrawn; the verified list was added to the fetch) are matched to the product by brand and to the indication by its terms; the approving action is the Drugs@FDA submission approved on the list's date, so a curated action becomes `accelerated_approval` and an uncurated one (Keytruda S5, S16) is added with the list's indication. A conversion (`conversion_to_full`, `CONVERTS`) and a withdrawal (`accelerated_approval_withdrawn`, `WITHDRAWS`) are decisions of their own on their date, naming the submission when only one was approved that day (Keytruda's 2016-10-24 conversion names neither S8 nor S12). The label's section 1 "approved under accelerated approval based on ..." sentence sets `decision.basis` when one accelerated approval is open in the indication. Post-marketing requirements become `obligation` rows (reference, text, projected completion) with the confirmatory trial when the text names it or quotes its registered title (Krazati 4378-1 quotes KRYSTAL-12's). EMA: the medicines report's conditional flag makes the decision `conditional_ma` (still an authorisation for `precedent`), and Annex II.E of the product information gives the specific obligations (Lumykras: CodeBreaK 202, Q4 2027; Krazati: KRYSTAL-12, Q2/2027). FDA's surrogate table rows naming NSCLC (ORR, PFS, DFS) show under the decisions in `trace`. Real cache, NSCLC: 7 accelerated approvals, 4 conversions, 1 withdrawal, 2 conditional MAs, 4 obligations. `designer trace sotorasib` shows the accelerated approval based on ORR and DoR, requirement 4071-1 (projected 2022-07-30, marked past) and the EU conditional MA with its obligation; the MCP `trace_product` carries the same. Not covered: a conditional MA since made standard (the report keeps only today's state: Rybrevant reads "No"), and EMA renewals. AD and COPD graph tables identical to `main`. |
| O5 | regulator comments with oncology stances, ODAC, `precedent` by facet, MCP and atlas | `designer precedent PFS --indication nsclc --biomarker "KRAS G12C"` lists CodeBreaK 200 and KRYSTAL-12 with standing and a quoted comment |
| | *as built* | **Regulator voice:** oncology documents are read with oncology endpoint names (PFS, OS, ORR, DoR, EFS, DFS, pCR, BICR, RECIST; acronyms by case) and oncology doubt ("cannot be reliably interpreted", "may not be reliable", "confounded", "systemic bias"), which is read before the general stances (the ODAC minutes say the committee "agreed" the endpoint cannot be reliably interpreted). Each comment names the named endpoint it judges (`comment.named_endpoint_id`). New documents: FDA's briefing document and final summary minutes for ODAC, 5 October 2023 (sotorasib, CodeBreaK 200; `fda_meetings` in the scope, fetched from www.fda.gov/media), EMA's Keytruda II/0011 (KEYNOTE-024) and Opdivo II/0002 (CheckMate 057) variation reports. NSCLC comments with the rules: 2 before, 32 after (18 name their endpoint). **Facets:** `graph.trial_facet` gives each oncology trial its biomarker, line and setting, from the narrower indication of an approval it supports or is to verify, then from knowledge base terms (biomarkers, treatment settings) in its registered titles and conditions (of 31 NSCLC trials: 16 with a biomarker, 24 a line, 28 a setting). **`precedent`** takes a named endpoint when no measurement matches ("PFS"), `--biomarker` (a gene takes every alteration under it), `--line` ("second" includes later lines) and `--setting`; rows show the trial's facets and hazard ratios, standing shows accelerated approvals and conditional MAs, and with a facet the comments are those about the trials shown or their products' programmes. The MCP `find_precedent` takes the same arguments. **Atlas:** an "Oncology trials" filter keeps the trials with the chosen biomarkers, lines and settings (and their products); FDA standing reads "Accelerated" until a conversion, EMA "Conditional". `designer precedent PFS --indication nsclc --biomarker "KRAS G12C"` lists CodeBreaK 100 and 200 (Lumykras: accelerated approval, conditional MA) and KRYSTAL-12 (Krazati: same) with their hazard ratios, and quotes ODAC: "A majority of the committee agreed that the primary endpoint, PFS per BICR cannot be reliably interpreted in CodeBreak200." AD and COPD graph tables identical to `main`. |

## Settled

Luke said "Build it" without answering the open questions, so the plan's
defaults hold: NSCLC, the eight products, all settings, PubMed only (no
congress abstracts), ODAC in O5, one database, NCIt plus the knowledge base's
own ids.
