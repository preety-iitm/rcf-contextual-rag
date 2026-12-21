"""Deterministic unit and numeric normalizer for Module 6 experimental records.

Converts pressure (``bar``, ``atm``, ``psi``, ``kPa`` -> ``MPa``),
time (``min``, ``s``, ``d`` -> ``h``), temperature (``K``, ``°F`` -> ``°C``),
and reactor volume (``L`` -> ``mL``) strictly into normalized numeric fields
while leaving every ``*_raw`` string, ``yield_basis``, and ``selectivity_basis``
completely untouched and verbatim.
"""

from __future__ import annotations

import re

from src.schemas.document import NOT_REPORTED
from src.schemas.experiment import ExperimentRecord

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_PRESSURE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mpa|kpa|pa|bar|atm|psi)\b",
    re.IGNORECASE,
)
_TIME_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hours?|min|mins|minutes?|s|sec|secs|seconds?|d|days?)\b",
    re.IGNORECASE,
)
_TEMP_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(°\s*c|deg\s*c|celsius|°\s*f|fahrenheit|k)\b",
    re.IGNORECASE,
)
_VOLUME_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(ml|l|liters?|litres?)\b",
    re.IGNORECASE,
)
_MASS_RATIO_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:g\s*/\s*g|wt%|wt\s*%)\b",
    re.IGNORECASE,
)
_FIRST_VALUE_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _clean_text_for_num(raw: str) -> str:
    return raw.replace(",", "").replace("\u00a0", " ").replace("\x06", " ± ").strip()


def normalize_pressure_to_mpa(raw: str | None) -> float | None:
    """Convert raw pressure string (bar/atm/psi/kPa/MPa) into MPa, or ``None``."""
    if not raw or raw == NOT_REPORTED:
        return None
    m = _PRESSURE_RE.search(_clean_text_for_num(raw))
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "mpa":
        return round(val, 4)
    if unit == "bar":
        return round(val * 0.1, 4)
    if unit == "atm":
        return round(val * 0.101325, 4)
    if unit == "psi":
        return round(val * 0.00689476, 4)
    if unit == "kpa":
        return round(val * 0.001, 4)
    if unit == "pa":
        return round(val * 1e-6, 6)
    return None


def normalize_time_to_h(raw: str | None) -> float | None:
    """Convert raw duration string (min/s/d/h) into hours, or ``None``."""
    if not raw or raw == NOT_REPORTED:
        return None
    m = _TIME_RE.search(_clean_text_for_num(raw))
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("h"):
        return round(val, 4)
    if unit.startswith("min"):
        return round(val / 60.0, 4)
    if unit.startswith("s"):
        return round(val / 3600.0, 5)
    if unit.startswith("d"):
        return round(val * 24.0, 4)
    return None


def normalize_temperature_to_c(raw: str | None) -> float | None:
    """Convert raw temperature string (K/°F/°C) into °C, or ``None``."""
    if not raw or raw == NOT_REPORTED:
        return None
    m = _TEMP_RE.search(_clean_text_for_num(raw))
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower().replace(" ", "")
    if unit in {"°c", "degc", "celsius"}:
        return round(val, 2)
    if unit == "k":
        return round(val - 273.15, 2)
    if unit in {"°f", "fahrenheit"}:
        return round((val - 32.0) * 5.0 / 9.0, 2)
    return None


def normalize_volume_to_ml(raw: str | None) -> float | None:
    """Convert raw reactor volume string (L/mL) into mL, or ``None``."""
    if not raw or raw == NOT_REPORTED:
        return None
    m = _VOLUME_RE.search(_clean_text_for_num(raw))
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "ml":
        return round(val, 2)
    if unit.startswith("l"):
        return round(val * 1000.0, 2)
    return None


def extract_primary_float(raw: str | None) -> float | None:
    """Extract the leading central numeric value from strings like ``'25.2 ± 3.1 wt%'``."""
    if not raw or raw == NOT_REPORTED:
        return None
    cleaned = _clean_text_for_num(raw)
    # Skip ranges like "10-20 wt%" where no single central value exists
    if re.match(r"^\s*\d+(?:\.\d+)?\s*[-–—]\s*\d+(?:\.\d+)?", cleaned):
        return None
    # Skip inequalities like "<3 wt%" where exact point value is not reported
    if re.match(r"^\s*[<>≤≥]\s*\d", cleaned):
        return None
    m = _FIRST_VALUE_RE.search(cleaned)
    return float(m.group(1)) if m else None


def normalize_ratio(raw: str | None) -> float | None:
    """Extract catalyst-to-biomass ratio as g/g float (converts ``10 wt%`` -> ``0.1``)."""
    if not raw or raw == NOT_REPORTED:
        return None
    cleaned = _clean_text_for_num(raw)
    # Handle "0.3 g / 3 g" or "0.3 g per 3 g"
    div_m = re.search(r"(\d+(?:\.\d+)?)\s*g\s*(?:/|per)\s*(\d+(?:\.\d+)?)\s*g", cleaned, re.I)
    if div_m and float(div_m.group(2)) > 0:
        return round(float(div_m.group(1)) / float(div_m.group(2)), 4)
    # Handle "10 wt%"
    wt_m = re.search(r"(\d+(?:\.\d+)?)\s*wt\s*%", cleaned, re.I)
    if wt_m:
        return round(float(wt_m.group(1)) / 100.0, 4)
    # Handle "0.10 g/g"
    gg_m = re.search(r"(\d+(?:\.\d+)?)\s*g\s*/\s*g", cleaned, re.I)
    if gg_m:
        return round(float(gg_m.group(1)), 4)
    return extract_primary_float(cleaned)


def normalize_experiment_record(record: ExperimentRecord) -> ExperimentRecord:
    """Populate missing/convertible normalized numeric fields without altering ``*_raw``."""
    rc = record.reaction_conditions
    if rc.temperature_c is None:
        rc.temperature_c = normalize_temperature_to_c(rc.temperature_raw)
    elif rc.temperature_raw != NOT_REPORTED:
        # Re-check deterministic unit conversion so e.g. Kelvin always converts consistently
        conv_t = normalize_temperature_to_c(rc.temperature_raw)
        if conv_t is not None:
            rc.temperature_c = conv_t

    if rc.pressure_raw != NOT_REPORTED:
        conv_p = normalize_pressure_to_mpa(rc.pressure_raw)
        if conv_p is not None:
            rc.pressure_mpa = conv_p

    if rc.reaction_time_raw != NOT_REPORTED:
        conv_h = normalize_time_to_h(rc.reaction_time_raw)
        if conv_h is not None:
            rc.reaction_time_h = conv_h

    if rc.catalyst_to_biomass_ratio is None and rc.catalyst_to_biomass_ratio_raw != NOT_REPORTED:
        rc.catalyst_to_biomass_ratio = normalize_ratio(rc.catalyst_to_biomass_ratio_raw)

    rx = record.reactor_configuration
    if rx.reactor_volume_raw != NOT_REPORTED:
        conv_v = normalize_volume_to_ml(rx.reactor_volume_raw)
        if conv_v is not None:
            rx.reactor_volume_ml = conv_v

    bf = record.biomass_feedstock
    if bf.lignin_content_wt_pct is None and bf.lignin_content_raw != NOT_REPORTED:
        bf.lignin_content_wt_pct = extract_primary_float(bf.lignin_content_raw)

    cat = record.catalyst_properties
    if cat.metal_loading_wt_pct is None and cat.metal_loading_raw != NOT_REPORTED:
        cat.metal_loading_wt_pct = extract_primary_float(cat.metal_loading_raw)

    out = record.experimental_outcomes
    if out.lignin_oil_yield_val is None and out.lignin_oil_yield_raw != NOT_REPORTED:
        out.lignin_oil_yield_val = extract_primary_float(out.lignin_oil_yield_raw)
    if out.monomer_yield_val is None and out.monomer_yield_raw != NOT_REPORTED:
        out.monomer_yield_val = extract_primary_float(out.monomer_yield_raw)

    return record
