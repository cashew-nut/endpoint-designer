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
    # False when the EU never authorised the product, so it has no SmPC.
    smpc: bool = True
    # A product in development, with no US label or EU authorisation for
    # anything: where it stands, as curated (with the date it was checked).
    # Its evidence is the registry and publications.
    development: str | None = None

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
    drug_class_id="il4_il13_inhibitor",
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
    drug_class_id="il4_il13_inhibitor",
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

# ── In development (no label, no EU authorisation) ────────────────────────
# Competitor programmes ClinDev tracks before they reach a regulator. Their
# evidence is the registry and PubMed. Status checked on 2026-12-16.

ROCATINLIMAB = ProductScope(
    product="Rocatinlimab", inn="rocatinlimab", fda_brand=None, ema_name="Rocatinlimab", drug_class_id=None,
    trials=("NCT05398445", "NCT05651711"),  # ROCKET-IGNITE, ROCKET-HORIZON (Lancet 2026, PMID 41314226)
    codes=("AMG 451", "KHK4083"),
    # The Lancet abstract calls them IGNITE and HORIZON.
    trial_names=(("IGNITE", "NCT05398445"), ("HORIZON", "NCT05651711")),
    smpc=False,
    development="phase 3 (ROCKET); Amgen ended its collaboration with Kyowa Kirin in early 2026, which took the "
                "programme back",
)
AMLITELIMAB = ProductScope(
    product="Amlitelimab", inn="amlitelimab", fda_brand=None, ema_name="Amlitelimab", drug_class_id=None,
    trials=("NCT06130566", "NCT06181435"),  # COAST-1, COAST-2 (Lancet 2026, PMID 43112881)
    codes=("SAR445229", "KY1005"),
    trial_names=(("COAST-2", "NCT06181435"),),  # registry record has no acronym
    smpc=False,
    development="phase 3 (OCEANA programme); vIGA-AD 0/1 at week 24 met in COAST-1 and COAST-2; in the "
                "treatment-policy analysis the co-primaries were met in COAST-1, not in COAST-2",
)
TOZORAKIMAB = ProductScope(
    product="Tozorakimab", inn="tozorakimab", fda_brand=None, ema_name="Tozorakimab", drug_class_id=None,
    trials=("NCT05166889", "NCT05158387"),  # OBERON, TITANIA (NEJM 2026, PMID 42708515)
    codes=("MEDI3506",),
    smpc=False,
    development="phase 3; OBERON and TITANIA met their primary endpoint (2026), PROSPERO and MIRANDA ongoing",
)
ITEPEKIMAB = ProductScope(
    product="Itepekimab", inn="itepekimab", fda_brand=None, ema_name="Itepekimab", drug_class_id=None,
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
}


# What `designer build` and `fetch` cover by default: every indication, once.
ALL = ("atopic_dermatitis", "copd")


def get_scopes(names: str) -> list[Scope]:
    """'all', or comma-separated scope names."""
    wanted = ALL if names.strip().lower() == "all" else [n.strip() for n in names.split(",") if n.strip()]
    return [get_scope(n) for n in wanted]


def get_scope(name: str) -> Scope:
    try:
        return SCOPES[name]
    except KeyError:
        raise KeyError(f"unknown scope {name!r}; known: {', '.join(sorted(SCOPES))}") from None
