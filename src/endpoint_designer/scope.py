"""What a build covers: products in one indication.

Everything here is a curated fact a person checked, and the build records it
as such (`method = 'curated'`). Everything else is read from the sources.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FdaSubmission:
    """An FDA action that approved this product for this indication.

    Drugs@FDA lists every submission but not which indication each one added,
    so the ones that matter are named here (checked against the approval dates
    in openFDA `drugsfda` and the letters in scripts/fda_review_urls.tsv)."""

    submission_type: str  # ORIG | SUPPL
    submission_number: str
    population: str
    # When the approving action sits on an application the current label does
    # not list (Nemluvio's AD approval is its own BLA, 761391).
    application: str | None = None
    # Oncology: what narrows the indication this action approved, as the
    # label's section 1 words it (Indication facets in docs/ONCOLOGY.md).
    facets: Facets | None = None


@dataclass(frozen=True)
class Facets:
    """Where in a tumour type an approval sits. Each is a short controlled
    word or None: setting (metastatic, locally_advanced, stage_iii,
    adjuvant, neoadjuvant, perioperative), line (first, second_plus),
    biomarker (free text as the label writes it, e.g. "PD-L1 TPS >=50%",
    "EGFR exon 19 deletion or L858R", "KRAS G12C"), combination (monotherapy
    or what it is given with)."""

    setting: str | None = None
    line: str | None = None
    biomarker: str | None = None
    combination: str | None = None
    trials: tuple[str, ...] = ()  # the NCT ids the approval rests on

    def label(self, parent: str) -> str:
        bits = [self.setting and self.setting.replace("_", " "), self.line and f"{self.line.replace('_', ' ')} line",
                self.biomarker, self.combination]
        return f"{parent}: " + ", ".join(b for b in bits if b)

    def key(self) -> tuple:
        return (self.setting, self.line, self.biomarker, self.combination)


@dataclass(frozen=True)
class ProductScope:
    product: str  # brand name as the EMA lists it
    inn: str
    fda_brand: str | None  # openfda.brand_name; None when there is no US label for the indication
    ema_name: str  # "Name of medicine" in the EMA medicines report
    drug_class_id: str | None  # clinical_endpoints vocab drug_classes.yaml id, None if the vocab lacks one
    fda_submissions: tuple[FdaSubmission, ...] = ()
    # Pivotal trials no FDA label cites, e.g. a product the EU approved and the
    # US did not. Label-cited trials need no entry here.
    trials: tuple[str, ...] = ()
    # Development codes, so a registry record that names only the code still
    # links the trial to the product ("PF-04965842" for abrocitinib).
    codes: tuple[str, ...] = ()
    # Names the EU SmPC uses for a trial that its registry record does not
    # carry (no acronym, no study id that matches): (name, NCT id).
    trial_names: tuple[tuple[str, str], ...] = ()
    # EMA assessment reports that discuss this indication, as paths under
    # https://www.ema.europa.eu/en/documents/: the initial public assessment
    # report, plus the variation that added the indication or population.
    ema_reports: tuple[str, ...] = ()
    # FDA advisory committee (ODAC) documents on this indication, as (meeting
    # date, kind, id) with the document at https://www.fda.gov/media/<id>/download.
    # kind: briefing (FDA's briefing document) | minutes (final summary minutes).
    fda_meetings: tuple[tuple[str, str, str], ...] = ()
    # False when the EU never authorised the product, so it has no SmPC.
    smpc: bool = True
    # A product in development, with no US label or EU authorisation for
    # anything: where it stands, as curated (with the date it was checked).
    # Its evidence is the registry and publications.
    development: str | None = None
    # Look the US label up by application number rather than brand: a brand
    # search for KEYTRUDA finds KEYTRUDA QLEX (another BLA) first.
    fda_application: str | None = None

    @property
    def smpc_slug(self) -> str:
        """The EMA product-information PDF's name: {slug}-epar-product-information_en.pdf."""
        return self.ema_name.lower().replace(" ", "-")


@dataclass(frozen=True)
class Scope:
    name: str
    indication_id: str
    indication_label: str
    # Matched (case-insensitively) against the start of label section 14.x
    # headings and against EMA indication text.
    indication_terms: tuple[str, ...]
    ta_id: str  # clinical_endpoints therapeutic_areas.yaml id, passed to conform
    products: tuple[ProductScope, ...] = field(default_factory=tuple)
    # How far into a label section-14.x heading the indication terms may
    # appear (see parse.label.Section.matches).
    heading_window: int = 45
    # NCI Thesaurus code for the indication (oncology), and whether the
    # build reads FDA's oncology pages (accelerated approval lists,
    # surrogate endpoint table) for it.
    ncit_code: str | None = None
    oncology: bool = False

    def label_sections(self, parsed) -> list:
        """The label's section-14 subsections about this indication."""
        return parsed.sections_for(self.indication_terms, self.heading_window)


# ── Regulatory guidance ──────────────────────────────────────────────────
# FDA guidances and EMA scientific guidelines that say what an endpoint in
# an indication should be. Fetched whole (www.fda.gov/media and EMA's
# documents, not accessdata), cut into passages for search, and tied to the
# indications they apply to. `applies_to` holds indication ids, "oncology"
# (every oncology scope) or "*" (every scope: statistics guidance).


@dataclass(frozen=True)
class Guidance:
    key: str          # cache key
    agency: str       # FDA | EMA
    title: str
    reference: str    # EMA document number or FDA docket
    status: str       # final | draft
    date: str         # issued (FDA) or adopted (EMA), YYYY-MM
    url: str
    applies_to: tuple[str, ...]
    about: str        # what it settles about endpoints, in a line

    def applies(self, scope: Scope) -> bool:
        return ("*" in self.applies_to or scope.indication_id in self.applies_to
                or (scope.oncology and "oncology" in self.applies_to))


GUIDANCE: tuple[Guidance, ...] = (
    Guidance("fda_copd_sgrq", "FDA",
             "Chronic Obstructive Pulmonary Disease: Use of the St. George's Respiratory Questionnaire as a PRO "
             "Assessment Tool", "FDA-2017-D-6821", "final", "2018-03",
             "https://www.fda.gov/media/71121/download", ("copd",),
             "SGRQ as a PRO efficacy endpoint in COPD: versions, scoring, the 4-unit minimum clinically important difference"),
    Guidance("ema_copd", "EMA",
             "Guideline on clinical investigation of medicinal products in the treatment of chronic obstructive "
             "pulmonary disease (COPD)", "EMA/CHMP/483572/2012-corr1", "final", "2012-06",
             "https://www.ema.europa.eu/en/documents/scientific-guideline/"
             "guideline-clinical-investigation-medicinal-products-treatment-chronic-obstructive-pulmonary-disease_en.pdf",
             ("copd",),
             "EU COPD trials: lung function and symptom co-primaries, exacerbation definitions and duration, "
             "patient-reported outcomes"),
    Guidance("fda_cancer_endpoints", "FDA", "Clinical Trial Endpoints for the Approval of Cancer Drugs and Biologics",
             "FDA-2005-D-0225", "final", "2018-12", "https://www.fda.gov/media/71195/download", ("oncology",),
             "OS, PFS, ORR, DoR and others: which supports traditional or accelerated approval, and how to assess "
             "them (blinded independent review)"),
    Guidance("fda_nsclc_endpoints", "FDA",
             "Clinical Trial Endpoints for the Approval of Non-Small Cell Lung Cancer Drugs and Biologics",
             "FDA-2011-D-0432", "final", "2015-04", "https://www.fda.gov/media/116860/download", ("nsclc",),
             "NSCLC endpoints: OS, PFS, ORR, symptom endpoints and their assessment"),
    Guidance("fda_oncology_accelerated_approval", "FDA",
             "Clinical Trial Considerations to Support Accelerated Approval of Oncology Therapeutics",
             "FDA-2023-D-0110", "draft", "2023-03", "https://www.fda.gov/media/166431/download", ("oncology",),
             "single-arm against randomised trials for accelerated approval; ORR and the confirmatory trial"),
    Guidance("ema_anticancer", "EMA", "Guideline on the clinical evaluation of anticancer medicinal products",
             "EMA/CHMP/205/95 Rev.6", "final", "2023-11",
             "https://www.ema.europa.eu/en/documents/scientific-guideline/"
             "guideline-clinical-evaluation-anticancer-medicinal-products-revision-6_en.pdf", ("oncology",),
             "EU oncology: OS, PFS, ORR in single-arm trials, estimands, independent review"),
    Guidance("fda_ich_e9r1", "FDA",
             "E9(R1) Statistical Principles for Clinical Trials: Addendum: Estimands and Sensitivity Analysis in "
             "Clinical Trials", "FDA-2017-D-6113", "final", "2021-05", "https://www.fda.gov/media/148473/download",
             ("*",), "estimands: intercurrent events and their strategies, the population-level summary"),
    Guidance("fda_multiple_endpoints", "FDA", "Multiple Endpoints in Clinical Trials", "FDA-2016-D-4460", "final",
             "2022-10", "https://www.fda.gov/media/162416/download", ("*",),
             "co-primary and composite endpoints, multiplicity and the type I error"),
)


def guidance_for(scopes) -> list[Guidance]:
    """The guidance any of these scopes needs, each once."""
    return [g for g in GUIDANCE if any(g.applies(sc) for sc in scopes)]


DUPIXENT = ProductScope(
    product="Dupixent",
    inn="dupilumab",
    fda_brand="DUPIXENT",
    ema_name="Dupixent",
    drug_class_id="il4_il13_inhibitor",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "adults"),
        FdaSubmission("SUPPL", "12", "adolescents 12 to 17 years"),
    ),
    codes=("REGN668", "SAR231893"),
    ema_reports=(
        "assessment-report/dupixent-epar-public-assessment-report_en.pdf",
        "variation-report/dupixent-h-c-4390-ii-0012-epar-assessment-report-variation_en.pdf",
    ),
)

# Approving actions checked against openFDA drugsfda on 2026-12-16.
ADTRALZA = ProductScope(
    product="Adtralza", inn="tralokinumab", fda_brand="ADBRY", ema_name="Adtralza",
    drug_class_id="il13_inhibitor",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "adults"),
        FdaSubmission("SUPPL", "1", "pediatric patients 12 to 17 years"),
    ),
    codes=("CAT-354",),
    ema_reports=(
        "assessment-report/adtralza-epar-public-assessment-report_en.pdf",
    ),
)
EBGLYSS = ProductScope(
    product="Ebglyss", inn="lebrikizumab", fda_brand="EBGLYSS", ema_name="Ebglyss",
    drug_class_id="il13_inhibitor",
    fda_submissions=(FdaSubmission("ORIG", "1", "adults and pediatric patients 12 years and older"),),
    codes=("LY3650150",),
    ema_reports=(
        "assessment-report/ebglyss-epar-public-assessment-report_en.pdf",
    ),
)
NEMLUVIO = ProductScope(
    product="Nemluvio", inn="nemolizumab", fda_brand="NEMLUVIO", ema_name="Nemluvio",
    drug_class_id="il31_inhibitor",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "adults and pediatric patients 12 years and older", application="BLA761391"),
    ),
    codes=("CD14152",),
    ema_reports=(
        "assessment-report/nemluvio-epar-public-assessment-report_en.pdf",
    ),
)
RINVOQ = ProductScope(
    product="Rinvoq", inn="upadacitinib", fda_brand="RINVOQ", ema_name="Rinvoq",
    drug_class_id="jak_inhibitor",
    fda_submissions=(FdaSubmission("SUPPL", "4", "adults and pediatric patients 12 years and older"),),
    codes=("ABT-494",),
    trial_names=(("MEASURE UP 2", "NCT03607422"),),  # registry record has no acronym
    ema_reports=(
        "variation-report/rinvoq-h-c-004760-x-0006-g-epar-assessment-report-variation_en.pdf",
    ),
)
CIBINQO = ProductScope(
    product="Cibinqo", inn="abrocitinib", fda_brand="CIBINQO", ema_name="Cibinqo",
    drug_class_id="jak_inhibitor",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "adults"),
        FdaSubmission("SUPPL", "1", "pediatric patients 12 to 17 years"),
    ),
    codes=("PF-04965842",),
    ema_reports=(
        "assessment-report/cibinqo-epar-public-assessment-report_en.pdf",
    ),
)
# EU-authorised for AD, never US-approved for it: the precedent contrast.
OLUMIANT = ProductScope(
    product="Olumiant", inn="baricitinib", fda_brand=None, ema_name="Olumiant",
    drug_class_id="jak_inhibitor",
    trials=("NCT03334396", "NCT03334422", "NCT03733301"),  # BREEZE-AD1, -AD2, -AD7
    codes=("LY3009104", "INCB028050"),
    ema_reports=(
        "variation-report/olumiant-h-c-4085-ii-0016-epar-assessment-report-variation_en.pdf",
    ),
)

# ── COPD ──────────────────────────────────────────────────────────────────
# Approving actions checked against openFDA drugsfda on 2026-12-16; EMA
# standing from the medicines report of the same day.

DUPIXENT_COPD = ProductScope(
    product="Dupixent", inn="dupilumab", fda_brand="DUPIXENT", ema_name="Dupixent",
    drug_class_id="il4_il13_inhibitor",
    fda_submissions=(FdaSubmission("SUPPL", "64", "adults with inadequately controlled COPD and an eosinophilic "
                                                  "phenotype"),),
    codes=("REGN668", "SAR231893"),
    ema_reports=(
        "variation-report/dupixent-h-c-4390-ii-0079-epar-assessment-report-variation_en.pdf",
    ),
)
# FDA approved COPD on 2025-05-22; the CHMP recommended it on 2025-12-11
# (variation EMA/VR/0000257645). The EMA medicines report's indication column
# did not list COPD yet on 2026-12-16, so the EU standing comes from SmPC 4.1.
NUCALA = ProductScope(
    product="Nucala", inn="mepolizumab", fda_brand="NUCALA", ema_name="Nucala",
    drug_class_id="il5_inhibitor",
    fda_submissions=(FdaSubmission("SUPPL", "7", "adults with inadequately controlled COPD and an eosinophilic "
                                                 "phenotype", application="BLA125526"),),
    trials=("NCT02105961",),  # METREO: the label cites METREX and MATINEE only
    codes=("SB-240563",),
    trial_names=(("METREO", "NCT02105961"),),  # registry record has no acronym
    ema_reports=(
        "variation-report/nucala-vr-0000257645-epar-assessment-report-variation_en.pdf",
    ),
)
# FDA approved it in 2024; the EU application was withdrawn on 2025-10-30.
OHTUVAYRE = ProductScope(
    product="Ohtuvayre", inn="ensifentrine", fda_brand="OHTUVAYRE", ema_name="Ohtuvayre",
    drug_class_id="pde4_inhibitor",
    fda_submissions=(FdaSubmission("ORIG", "1", "adults"),),
    codes=("RPL554",),
    smpc=False,
    ema_reports=(
        "medicine-qa/questions-answers-withdrawal-application-marketing-authorisation-ohtuvayre-ensifentrine_en.pdf",
    ),
)
# The label numbers its trials and cites no registry ids. Trials 5 and 6
# (M2-124, M2-125; 1,525 and 1,571 randomised) and Trial 9 (2,354) match their
# registry records' enrolment; Trials 7 and 8 (EOS, HELIOS) have no table.
DALIRESP = ProductScope(
    product="Daxas", inn="roflumilast", fda_brand="DALIRESP", ema_name="Daxas",
    drug_class_id="pde4_inhibitor",
    fda_submissions=(FdaSubmission("ORIG", "1", "adults with severe COPD associated with chronic bronchitis and a "
                                                "history of exacerbations"),),
    trials=("NCT00297102", "NCT00297115", "NCT00313209", "NCT00424268", "NCT01443845"),
    codes=("BY217",),
    trial_names=(("Trial 5", "NCT00297102"), ("Trial 6", "NCT00297115"), ("Trial 9", "NCT01443845")),
    ema_reports=(
        "assessment-report/daxas-epar-public-assessment-report_en.pdf",
    ),
)

# ── Non-small cell lung cancer (oncology pilot, docs/ONCOLOGY.md) ─────────
# FDA actions matched to Drugs@FDA efficacy supplements by their action date
# (openFDA drugsfda, 2026-12-17); EMA standing from the medicines report of
# the same day. Labels are looked up by application number.

KEYTRUDA = ProductScope(
    product="Keytruda", inn="pembrolizumab", fda_brand="KEYTRUDA", ema_name="Keytruda",
    drug_class_id="pd1_inhibitor", fda_application="BLA125514",
    fda_submissions=(
        # One letter approved S8 and S12 together on 2016-10-24: first-line
        # TPS >=50% (KEYNOTE-024) and regular approval of the previously
        # treated TPS >=1% indication (KEYNOTE-010). Drugs@FDA does not say
        # which number is which, so both carry both.
        FdaSubmission("SUPPL", "8", "metastatic NSCLC: first line PD-L1 TPS >=50% (KEYNOTE-024) and previously "
                                    "treated PD-L1 TPS >=1% (KEYNOTE-010), one letter with S12",
                      facets=Facets(setting="metastatic", trials=("NCT02142738", "NCT01905657"))),
        FdaSubmission("SUPPL", "12", "metastatic NSCLC: first line PD-L1 TPS >=50% (KEYNOTE-024) and previously "
                                     "treated PD-L1 TPS >=1% (KEYNOTE-010), one letter with S8",
                      facets=Facets(setting="metastatic", trials=("NCT02142738", "NCT01905657"))),
        FdaSubmission("SUPPL", "35", "first-line metastatic non-squamous NSCLC with pemetrexed and platinum, no EGFR "
                                     "or ALK aberration",
                      facets=Facets("metastatic", "first", None, "pemetrexed and platinum chemotherapy",
                                    ("NCT02578680",))),
        FdaSubmission("SUPPL", "41", "first-line metastatic squamous NSCLC with carboplatin and paclitaxel or "
                                     "nab-paclitaxel",
                      facets=Facets("metastatic", "first", None, "carboplatin and paclitaxel or nab-paclitaxel",
                                    ("NCT02775435",))),
        FdaSubmission("SUPPL", "47", "first-line monotherapy, PD-L1 TPS >=1%, stage III not candidates for surgery "
                                     "or chemoradiation, or metastatic",
                      facets=Facets("metastatic", "first", "PD-L1 TPS >=1%", "monotherapy", ("NCT02220894",))),
        FdaSubmission("SUPPL", "128", "adjuvant after resection and platinum chemotherapy, stage IB (T2a >=4 cm), "
                                      "II or IIIA",
                      facets=Facets("adjuvant", None, None, "monotherapy", ("NCT02504372",))),
        FdaSubmission("SUPPL", "139", "resectable (T >=4 cm or node positive) NSCLC, neoadjuvant with platinum "
                                      "chemotherapy then adjuvant monotherapy",
                      facets=Facets("perioperative", None, None, "platinum-containing chemotherapy",
                                    ("NCT03425643",))),
    ),
    codes=("MK-3475", "SCH 900475"),
    # EMA's assessment of the first-line TPS >=50% variation (KEYNOTE-024), December 2016.
    ema_reports=("variation-report/keytruda-h-c-3820-ii-0011-epar-assessment-report-variation_en.pdf",),
)
TAGRISSO = ProductScope(
    product="Tagrisso", inn="osimertinib", fda_brand="TAGRISSO", ema_name="Tagrisso",
    drug_class_id="egfr_inhibitor", fda_application="NDA208065",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "metastatic EGFR T790M mutation-positive NSCLC that progressed on or after EGFR "
                                   "TKI therapy (accelerated approval)",
                      facets=Facets("metastatic", "second_plus", "EGFR T790M", "monotherapy")),
        FdaSubmission("SUPPL", "6", "metastatic EGFR T790M mutation-positive NSCLC after EGFR TKI therapy (regular "
                                    "approval)",
                      facets=Facets("metastatic", "second_plus", "EGFR T790M", "monotherapy", ("NCT02151981",))),
        FdaSubmission("SUPPL", "8", "first-line metastatic NSCLC with EGFR exon 19 deletion or exon 21 L858R",
                      facets=Facets("metastatic", "first", "EGFR exon 19 deletion or L858R", "monotherapy",
                                    ("NCT02296125",))),
        FdaSubmission("SUPPL", "21", "adjuvant after tumour resection, EGFR exon 19 deletion or L858R",
                      facets=Facets("adjuvant", None, "EGFR exon 19 deletion or L858R", "monotherapy",
                                    ("NCT02511106",))),
        FdaSubmission("SUPPL", "30", "first-line locally advanced or metastatic NSCLC with EGFR exon 19 deletion or "
                                     "L858R, with pemetrexed and platinum",
                      facets=Facets("metastatic", "first", "EGFR exon 19 deletion or L858R",
                                    "pemetrexed and platinum chemotherapy", ("NCT04035486",))),
        FdaSubmission("SUPPL", "33", "locally advanced unresectable (stage III) NSCLC with EGFR exon 19 deletion or "
                                     "L858R, not progressed after platinum chemoradiation",
                      facets=Facets("stage_iii", None, "EGFR exon 19 deletion or L858R", "monotherapy",
                                    ("NCT03521154",))),
    ),
    codes=("AZD9291",),
    ema_reports=("assessment-report/tagrisso-epar-public-assessment-report_en.pdf",),
)
IMFINZI = ProductScope(
    product="Imfinzi", inn="durvalumab", fda_brand="IMFINZI", ema_name="Imfinzi",
    drug_class_id="pdl1_inhibitor", fda_application="BLA761069",
    fda_submissions=(
        FdaSubmission("SUPPL", "2", "unresectable stage III NSCLC without progression after concurrent platinum "
                                    "chemoradiation",
                      facets=Facets("stage_iii", None, None, "monotherapy", ("NCT02125461",))),
        FdaSubmission("SUPPL", "33", "first-line metastatic NSCLC with tremelimumab and platinum chemotherapy, no "
                                     "EGFR or ALK aberration",
                      facets=Facets("metastatic", "first", None, "tremelimumab and platinum chemotherapy",
                                    ("NCT03164616",))),
        FdaSubmission("SUPPL", "43", "resectable (tumours >=4 cm or node positive) NSCLC, neoadjuvant with platinum "
                                     "chemotherapy then adjuvant monotherapy, no EGFR or ALK aberration",
                      facets=Facets("perioperative", None, None, "platinum-containing chemotherapy",
                                    ("NCT03800134",))),
    ),
    codes=("MEDI4736",),
    trial_names=(("PACIFIC", "NCT02125461"), ("POSEIDON", "NCT03164616")),
    ema_reports=("assessment-report/imfinzi-epar-public-assessment-report_en.pdf",),
)
OPDIVO = ProductScope(
    product="Opdivo", inn="nivolumab", fda_brand="OPDIVO", ema_name="Opdivo",
    drug_class_id="pd1_inhibitor", fda_application="BLA125554",
    fda_submissions=(
        FdaSubmission("SUPPL", "5", "metastatic non-squamous NSCLC progressing on or after platinum chemotherapy",
                      facets=Facets("metastatic", "second_plus", None, "monotherapy", ("NCT01673867",))),
        FdaSubmission("SUPPL", "80", "first-line metastatic NSCLC, PD-L1 >=1%, with ipilimumab, no EGFR or ALK "
                                     "aberration",
                      facets=Facets("metastatic", "first", "PD-L1 >=1%", "ipilimumab", ("NCT02477826",))),
        FdaSubmission("SUPPL", "82", "first-line metastatic or recurrent NSCLC with ipilimumab and 2 cycles of "
                                     "platinum-doublet chemotherapy",
                      facets=Facets("metastatic", "first", None, "ipilimumab and 2 cycles of platinum-doublet "
                                    "chemotherapy", ("NCT03215706",))),
        FdaSubmission("SUPPL", "112", "resectable NSCLC (tumours >=4 cm or node positive), neoadjuvant with "
                                      "platinum-doublet chemotherapy",
                      facets=Facets("neoadjuvant", None, None, "platinum-doublet chemotherapy", ("NCT02998528",))),
        FdaSubmission("SUPPL", "127", "resectable NSCLC (tumours >=4 cm or node positive), neoadjuvant with "
                                      "platinum-doublet chemotherapy then adjuvant monotherapy",
                      facets=Facets("perioperative", None, None, "platinum-doublet chemotherapy",
                                    ("NCT04025879",))),
    ),
    codes=("BMS-936558", "ONO-4538", "MDX-1106"),
    trial_names=(("CheckMate 77T", "NCT04025879"),),
    # EMA's scientific discussion of the non-squamous NSCLC variation (CheckMate 057), 2016.
    ema_reports=("variation-report/opdivo-h-c-003985-ii-0002-epar-scientific-discussion-variation_en.pdf",),
)
RYBREVANT = ProductScope(
    product="Rybrevant", inn="amivantamab", fda_brand="RYBREVANT", ema_name="Rybrevant",
    # An EGFR-MET bispecific antibody; the vocabulary has no class for that yet.
    drug_class_id="egfr_inhibitor", fda_application="BLA761210",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "locally advanced or metastatic NSCLC with EGFR exon 20 insertion, progressed on "
                                   "or after platinum chemotherapy (accelerated approval)",
                      facets=Facets("metastatic", "second_plus", "EGFR exon 20 insertion", "monotherapy",
                                    ("NCT02609776",))),
        FdaSubmission("SUPPL", "3", "first-line locally advanced or metastatic NSCLC with EGFR exon 20 insertion, "
                                    "with carboplatin and pemetrexed",
                      facets=Facets("metastatic", "first", "EGFR exon 20 insertion", "carboplatin and pemetrexed",
                                    ("NCT04538664",))),
        FdaSubmission("SUPPL", "5", "first-line locally advanced or metastatic NSCLC with EGFR exon 19 deletion or "
                                    "L858R, with lazertinib",
                      facets=Facets("metastatic", "first", "EGFR exon 19 deletion or L858R", "lazertinib",
                                    ("NCT04487080",))),
        FdaSubmission("SUPPL", "4", "locally advanced or metastatic NSCLC with EGFR exon 19 deletion or L858R that "
                                    "progressed on or after an EGFR TKI, with carboplatin and pemetrexed",
                      facets=Facets("metastatic", "second_plus", "EGFR exon 19 deletion or L858R",
                                    "carboplatin and pemetrexed", ("NCT04988295",))),
    ),
    codes=("JNJ-61186372",),
    trial_names=(("CHRYSALIS", "NCT02609776"),),
    ema_reports=("assessment-report/rybrevant-epar-public-assessment-report_en.pdf",),
)
# FDA: accelerated approval 2021-05-28, still open (FDA's ongoing list,
# 2026-12-14). EU: conditional marketing authorisation 2022-01-06.
LUMYKRAS = ProductScope(
    product="Lumykras", inn="sotorasib", fda_brand="LUMAKRAS", ema_name="Lumykras",
    drug_class_id="kras_g12c_inhibitor", fda_application="NDA214665",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "KRAS G12C-mutated locally advanced or metastatic NSCLC after at least one prior "
                                   "systemic therapy (accelerated approval)",
                      facets=Facets("metastatic", "second_plus", "KRAS G12C", "monotherapy", ("NCT03600883",))),
    ),
    trials=("NCT04303780",),  # CodeBreaK 200, the confirmatory trial; the label cites CodeBreaK 100 only
    codes=("AMG 510", "AMG510"),
    trial_names=(("CodeBreaK 100", "NCT03600883"), ("CodeBreaK 200", "NCT04303780")),
    ema_reports=("assessment-report/lumykras-epar-public-assessment-report_en.pdf",),
    # ODAC, 5 October 2023: can CodeBreaK 200's PFS per BICR be reliably interpreted? (10 no, 2 yes)
    fda_meetings=(("2023-10-05", "briefing", "172696"), ("2023-10-05", "minutes", "174559")),
)
# FDA: accelerated approval 2022-12-12, still open. EU: conditional MA 2024-01-05.
KRAZATI = ProductScope(
    product="Krazati", inn="adagrasib", fda_brand="KRAZATI", ema_name="Krazati",
    drug_class_id="kras_g12c_inhibitor", fda_application="NDA216340",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "KRAS G12C-mutated locally advanced or metastatic NSCLC after at least one prior "
                                   "systemic therapy (accelerated approval)",
                      facets=Facets("metastatic", "second_plus", "KRAS G12C", "monotherapy", ("NCT03785249",))),
    ),
    trials=("NCT04685135",),  # KRYSTAL-12, the confirmatory trial
    codes=("MRTX849",),
    ema_reports=("assessment-report/krazati-epar-public-assessment-report_en.pdf",),
)
# FDA: accelerated approval 2021-09-15, withdrawn 2024-07-15 (FDA's withdrawn
# list). EU: application withdrawn 2022-07-20. No US label is left.
EXKIVITY = ProductScope(
    product="Exkivity", inn="mobocertinib", fda_brand=None, ema_name="Exkivity",
    drug_class_id="egfr_inhibitor",
    fda_submissions=(
        FdaSubmission("ORIG", "1", "locally advanced or metastatic NSCLC with EGFR exon 20 insertion, progressed on "
                                   "or after platinum chemotherapy (accelerated approval, later withdrawn)",
                      application="NDA215310",
                      facets=Facets("metastatic", "second_plus", "EGFR exon 20 insertion", "monotherapy",
                                    ("NCT02716116",))),
    ),
    trials=("NCT02716116", "NCT04129502"),  # the phase 1/2 study; EXCLAIM-2, the confirmatory trial
    codes=("TAK-788", "AP32788"),
    trial_names=(("EXCLAIM-2", "NCT04129502"),),
    smpc=False,
    ema_reports=("withdrawal-report/withdrawal-assessment-report-exkivity_en.pdf",),
)

# ── In development (no label, no EU authorisation) ────────────────────────
# Programmes tracked before they reach a regulator. Their
# evidence is the registry and PubMed. Status checked on 2026-12-16.

ROCATINLIMAB = ProductScope(
    product="Rocatinlimab", inn="rocatinlimab", fda_brand=None, ema_name="Rocatinlimab",
    drug_class_id="ox40_pathway_inhibitor",
    trials=("NCT05398445", "NCT05651711"),  # ROCKET-IGNITE, ROCKET-HORIZON (Lancet 2026, PMID 41314226)
    codes=("AMG 451", "KHK4083"),
    # The Lancet abstract calls them IGNITE and HORIZON.
    trial_names=(("IGNITE", "NCT05398445"), ("HORIZON", "NCT05651711")),
    smpc=False,
    development="phase 3 (ROCKET); Amgen ended its collaboration with Kyowa Kirin in early 2026, which took the "
                "programme back",
)
AMLITELIMAB = ProductScope(
    product="Amlitelimab", inn="amlitelimab", fda_brand=None, ema_name="Amlitelimab",
    drug_class_id="ox40_pathway_inhibitor",
    trials=("NCT06130566", "NCT06181435"),  # COAST-1, COAST-2 (Lancet 2026, PMID 43112881)
    codes=("SAR445229", "KY1005"),
    trial_names=(("COAST-2", "NCT06181435"),),  # registry record has no acronym
    smpc=False,
    development="phase 3 (OCEANA programme); vIGA-AD 0/1 at week 24 met in COAST-1 and COAST-2; in the "
                "treatment-policy analysis the co-primaries were met in COAST-1, not in COAST-2",
)
TOZORAKIMAB = ProductScope(
    product="Tozorakimab", inn="tozorakimab", fda_brand=None, ema_name="Tozorakimab",
    drug_class_id="il33_inhibitor",
    trials=("NCT05166889", "NCT05158387"),  # OBERON, TITANIA (NEJM 2026, PMID 42708515)
    codes=("MEDI3506",),
    smpc=False,
    development="phase 3; OBERON and TITANIA met their primary endpoint (2026), PROSPERO and MIRANDA ongoing",
)
ITEPEKIMAB = ProductScope(
    product="Itepekimab", inn="itepekimab", fda_brand=None, ema_name="Itepekimab",
    drug_class_id="il33_inhibitor",
    trials=("NCT04701983", "NCT04751487"),  # AERIFY-1, AERIFY-2: registry results, no paper yet
    codes=("SAR440340", "REGN3500"),
    smpc=False,
    development="phase 3; AERIFY-1 met its primary endpoint and AERIFY-2 did not (2025)",
)

SCOPES: dict[str, Scope] = {
    "dupixent": Scope(
        name="dupixent",
        indication_id="atopic_dermatitis",
        indication_label="Atopic dermatitis",
        indication_terms=("atopic dermatitis",),
        ta_id="dermatology",
        products=(DUPIXENT,),
    ),
    "atopic_dermatitis": Scope(
        name="atopic_dermatitis",
        indication_id="atopic_dermatitis",
        indication_label="Atopic dermatitis",
        indication_terms=("atopic dermatitis",),
        ta_id="dermatology",
        products=(DUPIXENT, ADTRALZA, EBGLYSS, NEMLUVIO, RINVOQ, CIBINQO, OLUMIANT, ROCATINLIMAB, AMLITELIMAB),
    ),
    "copd": Scope(
        name="copd",
        indication_id="copd",
        indication_label="Chronic obstructive pulmonary disease",
        indication_terms=("chronic obstructive pulmonary disease", "copd"),
        ta_id="respiratory",
        products=(DUPIXENT_COPD, NUCALA, OHTUVAYRE, DALIRESP, TOZORAKIMAB, ITEPEKIMAB),
    ),
    "nsclc": Scope(
        name="nsclc",
        indication_id="nsclc",
        indication_label="Non-small cell lung cancer",
        indication_terms=("non-small cell lung cancer", "nsclc", "non-small cell lung carcinoma"),
        ta_id="oncology",
        products=(KEYTRUDA, TAGRISSO, IMFINZI, OPDIVO, RYBREVANT, LUMYKRAS, KRAZATI, EXKIVITY),
        heading_window=110,
        ncit_code="C2926",
        oncology=True,
    ),
}


# What `designer build` and `fetch` cover by default: every indication, once.
ALL = ("atopic_dermatitis", "copd", "nsclc")


def get_scopes(names: str) -> list[Scope]:
    """'all', or comma-separated scope names."""
    wanted = ALL if names.strip().lower() == "all" else [n.strip() for n in names.split(",") if n.strip()]
    return [get_scope(n) for n in wanted]


def get_scope(name: str) -> Scope:
    try:
        return SCOPES[name]
    except KeyError:
        raise KeyError(f"unknown scope {name!r}; known: {', '.join(sorted(SCOPES))}") from None
