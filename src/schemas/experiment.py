"""Six-category experiment-level Pydantic v2 schema for rcf-contextual-rag.

Scientific Integrity Rules:
- Every individual experimental run receives a unique ``experiment_id``
  (format: ``<paper_id>_EXP_001``, ``<paper_id>_EXP_002``, ...).
- Missing string fields strictly use ``"Not Reported"`` (``NOT_REPORTED``).
- Missing numeric fields strictly use ``None`` (serialized as JSON ``null``).
- Separate runs from the same paper are never merged, and all ``*_raw`` strings,
  ``yield_basis``, and ``selectivity_basis`` remain verbatim.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schemas.document import NOT_REPORTED


def _clean_nr(value: object) -> str:
    if value is None:
        return NOT_REPORTED
    text = str(value).strip()
    if not text:
        return NOT_REPORTED
    if text.lower() in {
        "n/a", "na", "none", "null", "n.r.", "nr", "n/r",
        "not reported", "-", "–", "—", "unknown", "tbd",
    }:
        return NOT_REPORTED
    return text


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ExperimentProvenance(_StrictModel):
    """Source-grounded provenance attached to every ``ExperimentRecord``."""

    paper_id: str = Field(min_length=1)
    paper_title: str = Field(default=NOT_REPORTED)
    doi: str = Field(default=NOT_REPORTED)
    year: int | None = Field(default=None, ge=1900, le=2100)
    section: str = Field(default=NOT_REPORTED)
    page_number: int = Field(ge=1)
    source_element: str = Field(default=NOT_REPORTED)
    methods_cross_ref: str = Field(default=NOT_REPORTED)
    verbatim_evidence: str = Field(default=NOT_REPORTED)
    source_table_id: str | None = None
    source_row_index: int | None = None
    validation_flags: list[str] = Field(default_factory=list)
    grounded: bool = True

    @field_validator(
        "paper_title", "doi", "section", "source_element",
        "methods_cross_ref", "verbatim_evidence",
        mode="before",
    )
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)


class BiomassFeedstock(_StrictModel):
    """Category 1: Biomass feedstock identity and composition."""

    feedstock_name: str = Field(default=NOT_REPORTED)
    feedstock_class: str = Field(default=NOT_REPORTED)  # Hardwood / Softwood / Herbaceous / Model compound
    particle_size: str = Field(default=NOT_REPORTED)
    lignin_content_raw: str = Field(default=NOT_REPORTED)
    lignin_content_wt_pct: float | None = None
    cellulose_wt_pct: float | None = None
    hemicellulose_wt_pct: float | None = None
    s_g_ratio: float | None = None
    composition_notes: str = Field(default=NOT_REPORTED)

    @field_validator(
        "feedstock_name", "feedstock_class", "particle_size",
        "lignin_content_raw", "composition_notes",
        mode="before",
    )
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)


class Pretreatment(_StrictModel):
    """Category 2: Biomass pretreatment (distinguishing native lignin-first RCF)."""

    pretreatment_applied: bool = False
    technique: str = Field(default=NOT_REPORTED)
    solvent_or_chemical: str = Field(default=NOT_REPORTED)
    temperature_c: float | None = None
    duration_h: float | None = None
    severity_factor: float | None = None
    pretreatment_delignification_pct: float | None = None

    @field_validator("technique", "solvent_or_chemical", mode="before")
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)


class CatalystProperties(_StrictModel):
    """Category 3: Catalyst composition, support, loading, and synthesis."""

    catalyst_name: str = Field(default=NOT_REPORTED)
    active_metal: str = Field(default=NOT_REPORTED)
    catalyst_type: str = Field(default=NOT_REPORTED)
    support_material: str = Field(default=NOT_REPORTED)
    metal_loading_raw: str = Field(default=NOT_REPORTED)
    metal_loading_wt_pct: float | None = None
    acid_cocatalyst_or_additive: str = Field(default=NOT_REPORTED)
    preparation_method: str = Field(default=NOT_REPORTED)

    @field_validator(
        "catalyst_name", "active_metal", "catalyst_type", "support_material",
        "metal_loading_raw", "acid_cocatalyst_or_additive", "preparation_method",
        mode="before",
    )
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)


class ReactionConditions(_StrictModel):
    """Category 4: Operating reaction conditions (raw + normalized units)."""

    temperature_raw: str = Field(default=NOT_REPORTED)
    temperature_c: float | None = None
    gas_atmosphere: str = Field(default=NOT_REPORTED)
    pressure_raw: str = Field(default=NOT_REPORTED)
    pressure_mpa: float | None = None
    hydrogen_donor: str = Field(default=NOT_REPORTED)
    solvent_composition: str = Field(default=NOT_REPORTED)
    reaction_time_raw: str = Field(default=NOT_REPORTED)
    reaction_time_h: float | None = None
    catalyst_to_biomass_ratio_raw: str = Field(default=NOT_REPORTED)
    catalyst_to_biomass_ratio: float | None = None

    @field_validator(
        "temperature_raw", "gas_atmosphere", "pressure_raw", "hydrogen_donor",
        "solvent_composition", "reaction_time_raw", "catalyst_to_biomass_ratio_raw",
        mode="before",
    )
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)


class ReactorConfiguration(_StrictModel):
    """Category 5: Reactor geometry, mode, and volume."""

    reactor_type: str = Field(default=NOT_REPORTED)
    operating_mode: str = Field(default=NOT_REPORTED)  # Batch / Semi-batch / Continuous
    reactor_volume_raw: str = Field(default=NOT_REPORTED)
    reactor_volume_ml: float | None = None

    @field_validator("reactor_type", "operating_mode", "reactor_volume_raw", mode="before")
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)


class ExperimentalOutcomes(_StrictModel):
    """Category 6: Outcomes preserving raw values, normalized numbers, and bases."""

    lignin_oil_yield_raw: str = Field(default=NOT_REPORTED)
    lignin_oil_yield_val: float | None = None
    monomer_yield_raw: str = Field(default=NOT_REPORTED)
    monomer_yield_val: float | None = None
    yield_basis: str = Field(default=NOT_REPORTED)
    product_selectivity_raw: str = Field(default=NOT_REPORTED)
    selectivity_basis: str = Field(default=NOT_REPORTED)
    lignin_conversion_pct: float | None = None
    delignification_pct: float | None = None
    carbohydrate_retention: str = Field(default=NOT_REPORTED)
    product_distribution: str = Field(default=NOT_REPORTED)

    @field_validator(
        "lignin_oil_yield_raw", "monomer_yield_raw", "yield_basis",
        "product_selectivity_raw", "selectivity_basis",
        "carbohydrate_retention", "product_distribution",
        mode="before",
    )
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)


class ExperimentRecord(_StrictModel):
    """Single atomic experimental run linking all 6 parameter/outcome categories."""

    experiment_id: str = Field(min_length=1)
    provenance: ExperimentProvenance
    biomass_feedstock: BiomassFeedstock = Field(default_factory=BiomassFeedstock)
    pretreatment: Pretreatment = Field(default_factory=Pretreatment)
    catalyst_properties: CatalystProperties = Field(default_factory=CatalystProperties)
    reaction_conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    reactor_configuration: ReactorConfiguration = Field(default_factory=ReactorConfiguration)
    experimental_outcomes: ExperimentalOutcomes = Field(default_factory=ExperimentalOutcomes)


class PaperMethodsCard(_StrictModel):
    """Pass-1 study-level context card extracted from Experimental / Materials & Methods."""

    paper_id: str = Field(min_length=1)
    paper_title: str = Field(default=NOT_REPORTED)
    doi: str = Field(default=NOT_REPORTED)
    year: int | None = None
    biomass_feedstock: BiomassFeedstock = Field(default_factory=BiomassFeedstock)
    pretreatment: Pretreatment = Field(default_factory=Pretreatment)
    catalyst_properties: CatalystProperties = Field(default_factory=CatalystProperties)
    baseline_reaction_conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    reactor_configuration: ReactorConfiguration = Field(default_factory=ReactorConfiguration)
    yield_calculation_formula: str = Field(default=NOT_REPORTED)
    default_yield_basis: str = Field(default=NOT_REPORTED)
    selectivity_calculation_formula: str = Field(default=NOT_REPORTED)
    default_selectivity_basis: str = Field(default=NOT_REPORTED)
    applies_broadly: bool = True
    methods_page_refs: list[int] = Field(default_factory=list)
    methods_verbatim_excerpt: str = Field(default=NOT_REPORTED)

    @field_validator(
        "paper_title", "doi", "yield_calculation_formula", "default_yield_basis",
        "selectivity_calculation_formula", "default_selectivity_basis",
        "methods_verbatim_excerpt",
        mode="before",
    )
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)


# ---------------------------------------------------------------------------
# Backwards-compatible aliases / helpers for earlier modules/tests
# ---------------------------------------------------------------------------
class MeasuredValue(_StrictModel):
    value: str = Field(default=NOT_REPORTED)
    unit: str = Field(default=NOT_REPORTED)
    basis: str = Field(default=NOT_REPORTED)

    @field_validator("value", "unit", "basis", mode="before")
    @classmethod
    def _norm(cls, v: object) -> str:
        return _clean_nr(v)

    @property
    def is_reported(self) -> bool:
        return self.value != NOT_REPORTED

    def format_value_unit(self) -> str:
        if self.value == NOT_REPORTED:
            return NOT_REPORTED
        if self.unit == NOT_REPORTED or self.unit.lower() in self.value.lower():
            return self.value
        return f"{self.value} {self.unit}"


ExtractionMode = Literal["table_row", "results_prose"]
