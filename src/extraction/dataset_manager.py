"""Module 6: Pandas comparative dataset exporter, loader, and filtering utilities.

Exports:
- ``experiments.json``    — Full nested Pydantic v2 records with provenance.
- ``experiments.csv``     — Flat comparative table (UTF-8).
- ``experiments.parquet`` — Flat columnar table via PyArrow.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.schemas.document import NOT_REPORTED
from src.schemas.experiment import ExperimentRecord

_SINGLE_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")
_RANGE_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\s*$")

REQUIRED_COLUMNS: tuple[str, ...] = (
    "paper_id",
    "feedstock",
    "pretreatment",
    "catalyst",
    "catalyst_support",
    "reactor",
    "temperature",
    "pressure",
    "solvent",
    "reaction_time",
    "lignin_oil_yield",
    "lignin_oil_yield_basis",
    "monomer_yield",
    "monomer_yield_basis",
    "product_selectivity",
    "selectivity_basis",
    "delignification",
    "source_reference",
    "doi",
    "page_number",
)


def _parse_numeric_bounds(raw_value: str) -> tuple[float | None, float | None]:
    if not raw_value or raw_value == NOT_REPORTED:
        return None, None
    sm = _SINGLE_NUM_RE.match(raw_value)
    if sm:
        v = float(sm.group(1))
        return v, v
    rm = _RANGE_NUM_RE.match(raw_value)
    if rm:
        a, b = float(rm.group(1)), float(rm.group(2))
        return min(a, b), max(a, b)
    return None, None


def flatten_experiment_record(record: ExperimentRecord) -> dict[str, Any]:
    """Flatten one ``ExperimentRecord`` into a single comparative row dict."""
    t_min, t_max = _parse_numeric_bounds(record.reaction_conditions.temperature.value)
    cat_display = (
        record.catalyst.catalyst_name
        if record.catalyst.catalyst_name != NOT_REPORTED
        else record.catalyst.catalyst_type_and_active_metal
    )
    return {
        "record_id": record.record_id,
        "paper_id": record.provenance.paper_id,
        "run_label": record.run_label,
        "feedstock": record.biomass.raw_feedstock,
        "biomass_lignin_content": record.biomass.lignin_content.format_value_unit(),
        "biomass_lignin_basis": record.biomass.lignin_content.basis,
        "particle_size": record.biomass.particle_size.format_value_unit(),
        "pretreatment": record.pretreatment.method,
        "pretreatment_solvent": record.pretreatment.solvent_or_chemical,
        "catalyst": cat_display,
        "catalyst_type_active_metal": record.catalyst.catalyst_type_and_active_metal,
        "catalyst_support": record.catalyst.support,
        "metal_loading": record.catalyst.metal_loading.format_value_unit(),
        "catalyst_to_biomass_ratio": record.catalyst.catalyst_to_biomass_ratio.format_value_unit(),
        "catalyst_preparation": record.catalyst.preparation_method,
        "reactor": record.reaction_conditions.reactor_type_and_configuration,
        "temperature": record.reaction_conditions.temperature.format_value_unit(),
        "temperature_min_c": t_min,
        "temperature_max_c": t_max,
        "pressure": record.reaction_conditions.h2_pressure_or_atmosphere.format_value_unit(),
        "solvent": record.reaction_conditions.solvent_composition,
        "reaction_time": record.reaction_conditions.reaction_duration.format_value_unit(),
        "catalyst_loading": record.reaction_conditions.catalyst_loading.format_value_unit(),
        "biomass_loading": record.reaction_conditions.biomass_loading.format_value_unit(),
        "lignin_oil_yield": record.outcomes.lignin_oil_yield.format_value_unit(),
        "lignin_oil_yield_basis": record.outcomes.lignin_oil_yield.basis,
        "monomer_yield": record.outcomes.monomer_yield.format_value_unit(),
        "monomer_yield_basis": record.outcomes.monomer_yield.basis,
        "product_selectivity": record.outcomes.product_selectivity.format_value_unit(),
        "selectivity_basis": record.outcomes.product_selectivity.basis,
        "delignification": record.outcomes.delignification_pct.format_value_unit(),
        "delignification_basis": record.outcomes.delignification_pct.basis,
        "lignin_conversion": record.outcomes.lignin_conversion.format_value_unit(),
        "lignin_conversion_basis": record.outcomes.lignin_conversion.basis,
        "individual_product_distribution": record.outcomes.individual_product_distribution,
        "other_reported_metrics": record.outcomes.other_reported_metrics,
        "source_reference": record.provenance.table_or_figure_ref,
        "doi": record.provenance.doi,
        "page_number": record.provenance.page_number,
        "extraction_stage": record.provenance.extraction_stage,
        "methods_linked_count": len(record.provenance.methods_linked_fields),
        "methods_linked_fields": "; ".join(record.provenance.methods_linked_fields),
        "validation_flag_count": len(record.provenance.validation_flags),
        "validation_flags": "; ".join(record.provenance.validation_flags),
        "supporting_text": record.provenance.supporting_text,
    }


def records_to_dataframe(records: Sequence[ExperimentRecord]) -> pd.DataFrame:
    """Convert validated ``ExperimentRecord`` objects into a flat Pandas DataFrame."""
    if not records:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS))
    rows = [flatten_experiment_record(rec) for rec in records]
    df = pd.DataFrame(rows)
    # Guarantee column ordering starts with record_id & core comparative fields
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    for col in missing:
        df[col] = NOT_REPORTED
    return df


def save_dataset(
    records: Sequence[ExperimentRecord],
    output_dir: Path,
    *,
    prefix: str = "experiments",
) -> tuple[Path, Path, Path]:
    """Export ``experiments.json``, ``experiments.csv``, and ``experiments.parquet``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}.json"
    csv_path = output_dir / f"{prefix}.csv"
    parquet_path = output_dir / f"{prefix}.parquet"

    serialized = [rec.model_dump(mode="json") for rec in records]
    json_path.write_text(json.dumps(serialized, indent=2, ensure_ascii=False), encoding="utf-8")

    df = records_to_dataframe(records)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    df.to_parquet(parquet_path, index=False, engine="pyarrow")
    return json_path, csv_path, parquet_path


def load_experiments_json(json_path: Path) -> list[ExperimentRecord]:
    """Load and validate full ``ExperimentRecord`` list from ``experiments.json``."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    return [ExperimentRecord.model_validate(item) for item in raw]


def load_experiments_dataframe(path: Path) -> pd.DataFrame:
    """Load comparative dataset from ``.parquet``, ``.csv``, or ``.json``."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path, engine="pyarrow")
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str).fillna(NOT_REPORTED)
    if suffix == ".json":
        return records_to_dataframe(load_experiments_json(path))
    raise ValueError(f"Unsupported dataset format: {path}")


def _mask_substring(series: pd.Series, value: str) -> pd.Series:
    return series.fillna("").astype(str).str.lower().str.contains(re.escape(value.lower().strip()), na=False)


def filter_experiments(
    df: pd.DataFrame,
    *,
    paper_id: str | None = None,
    feedstock: str | None = None,
    pretreatment: str | None = None,
    catalyst: str | None = None,
    catalyst_support: str | None = None,
    reactor: str | None = None,
    solvent: str | None = None,
    temp_min: float | None = None,
    temp_max: float | None = None,
    exclude_not_reported_temp: bool = True,
) -> pd.DataFrame:
    """Filter the comparative Pandas dataset without mutating reported values."""
    if df.empty:
        return df.copy()
    mask = pd.Series(True, index=df.index)

    if paper_id:
        mask &= df["paper_id"].fillna("").astype(str) == paper_id
    if feedstock:
        mask &= _mask_substring(df["feedstock"], feedstock)
    if pretreatment:
        mask &= _mask_substring(df["pretreatment"], pretreatment)
    if catalyst:
        mask &= _mask_substring(df["catalyst"], catalyst)
    if catalyst_support:
        mask &= _mask_substring(df["catalyst_support"], catalyst_support)
    if reactor:
        mask &= _mask_substring(df["reactor"], reactor)
    if solvent:
        mask &= _mask_substring(df["solvent"], solvent)

    if temp_min is not None or temp_max is not None:
        if "temperature_min_c" in df.columns and "temperature_max_c" in df.columns:
            t_low = pd.to_numeric(df["temperature_min_c"], errors="coerce")
            t_high = pd.to_numeric(df["temperature_max_c"], errors="coerce")
        else:
            parsed = df["temperature"].fillna("").astype(str).str.extract(r"(\d+(?:\.\d+)?)")
            t_low = pd.to_numeric(parsed[0], errors="coerce")
            t_high = t_low

        if temp_min is not None:
            cond = t_high >= temp_min
            mask &= cond if exclude_not_reported_temp else (cond | t_high.isna())
        if temp_max is not None:
            cond = t_low <= temp_max
            mask &= cond if exclude_not_reported_temp else (cond | t_low.isna())

    return df.loc[mask].copy().reset_index(drop=True)
