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
        products=(DUPIXENT, ADTRALZA, EBGLYSS, NEMLUVIO, RINVOQ, CIBINQO, OLUMIANT),
    ),
}


def get_scope(name: str) -> Scope:
    try:
        return SCOPES[name]
    except KeyError:
        raise KeyError(f"unknown scope {name!r}; known: {', '.join(sorted(SCOPES))}") from None
