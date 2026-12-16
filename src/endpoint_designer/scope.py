"""What a build covers. M1 covers one product in one indication.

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


@dataclass(frozen=True)
class ProductScope:
    product: str  # brand name as the EMA lists it
    inn: str
    fda_brand: str  # openfda.brand_name
    ema_name: str  # "Name of medicine" in the EMA medicines report
    drug_class_id: str  # clinical_endpoints vocab drug_classes.yaml id
    fda_submissions: tuple[FdaSubmission, ...] = ()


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
}


def get_scope(name: str) -> Scope:
    try:
        return SCOPES[name]
    except KeyError:
        raise KeyError(f"unknown scope {name!r}; known: {', '.join(sorted(SCOPES))}") from None
