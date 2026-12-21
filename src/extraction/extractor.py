"""Upgraded Module 6: Table-Aware, Two-Pass, Source-Grounded Experiment Extractor.

Features:
1. Atomic table bundling: caption + headers + rows + bracketed/lettered footnotes
   (including Wiley ``[a] ... [b] ...`` footnote recovery from ``page_texts`` and
   ``\\x06`` -> ``±`` restoration between digits).
2. Two-Pass Cross-Section Linking:
   - Pass 1 (``extract_methods_card``): builds a structured ``PaperMethodsCard``
     from Experimental / Materials & Methods (plus Abstract feedstock hints).
   - Pass 2 (``extract_experiments_from_table``): injects ``PaperMethodsCard``
     so every table row becomes its own ``ExperimentRecord`` (``<paper_id>_EXP_001``, ...)
     without ever merging distinct runs or overwriting table-specific parameters.
3. Deterministic unit normalization via ``src.extraction.normalizer``.
4. Strict source-grounding check: flags or rejects records missing ``doi``,
   ``page_number``, ``source_element``, or ``verbatim_evidence``.
5. Exports ``data/extracted/experiments.jsonl`` and flat ``experiments_dataset.csv``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.extraction.normalizer import normalize_experiment_record
from src.llm.client import FreeTierLLMClient, build_default_providers
from src.preprocessing.chunker import preprocess_and_chunk_document
from src.schemas.chunk import LinkedTable, PreprocessedDocument
from src.schemas.document import NOT_REPORTED, ParsedDocument
from src.schemas.experiment import (
    BiomassFeedstock,
    CatalystProperties,
    ExperimentalOutcomes,
    ExperimentProvenance,
    ExperimentRecord,
    PaperMethodsCard,
    Pretreatment,
    ReactionConditions,
    ReactorConfiguration,
)

logger = logging.getLogger(__name__)

_EXP_TABLE_CUE_RE = re.compile(
    r"\b(?:entry|run|catalyst|yield|monomer|oil|delignif|conversion|pressure|"
    r"solvent|cocatalyst|gas|time|recovery|biomass|fractionation|rcf)\b",
    re.IGNORECASE,
)
_FOOTNOTE_BLOCK_START_RE = re.compile(r"\[a\]\s+[A-Za-z]")
_WILEY_PM_RE = re.compile(r"(\d)\s*[\x06\ufffd]\s*(\d)")

_METHODS_CARD_PROMPT_TEMPLATE = """{
  "paper_title": "Not Reported",
  "doi": "Not Reported",
  "year": null,
  "biomass_feedstock": {
    "feedstock_name": "Not Reported",
    "feedstock_class": "Hardwood | Softwood | Herbaceous | Model compound | Not Reported",
    "particle_size": "Not Reported",
    "lignin_content_raw": "Not Reported",
    "lignin_content_wt_pct": null,
    "cellulose_wt_pct": null,
    "hemicellulose_wt_pct": null,
    "s_g_ratio": null,
    "composition_notes": "Not Reported"
  },
  "pretreatment": {
    "pretreatment_applied": false,
    "technique": "None (native milled/sieved lignin-first RCF) OR specific chemical/microwave/organosolv pretreatment OR Not Reported",
    "solvent_or_chemical": "Not Reported",
    "temperature_c": null,
    "duration_h": null,
    "severity_factor": null,
    "pretreatment_delignification_pct": null
  },
  "catalyst_properties": {
    "catalyst_name": "Not Reported",
    "active_metal": "Not Reported",
    "catalyst_type": "Not Reported",
    "support_material": "Not Reported",
    "metal_loading_raw": "Not Reported",
    "metal_loading_wt_pct": null,
    "acid_cocatalyst_or_additive": "Not Reported",
    "preparation_method": "Not Reported"
  },
  "baseline_reaction_conditions": {
    "temperature_raw": "Not Reported",
    "temperature_c": null,
    "gas_atmosphere": "Not Reported",
    "pressure_raw": "Not Reported",
    "pressure_mpa": null,
    "hydrogen_donor": "Not Reported",
    "solvent_composition": "Not Reported",
    "reaction_time_raw": "Not Reported",
    "reaction_time_h": null,
    "catalyst_to_biomass_ratio_raw": "Not Reported",
    "catalyst_to_biomass_ratio": null
  },
  "reactor_configuration": {
    "reactor_type": "Not Reported",
    "operating_mode": "Batch | Semi-batch | Continuous | Not Reported",
    "reactor_volume_raw": "Not Reported",
    "reactor_volume_ml": null
  },
  "yield_calculation_formula": "Not Reported",
  "default_yield_basis": "Not Reported",
  "selectivity_calculation_formula": "Not Reported",
  "default_selectivity_basis": "Not Reported",
  "applies_broadly": true,
  "methods_page_refs": [1],
  "methods_verbatim_excerpt": "Exact concise verbatim excerpt from Experimental/Methods."
}"""

_TABLE_EXTRACT_TEMPLATE = """{
  "records": [
    {
      "source_element": "Table 1, Entry 1",
      "page_number": 3,
      "section": "Results & Discussion",
      "methods_cross_ref": "Experimental Section, p. 11; Table 1 footnote [a]",
      "verbatim_evidence": "EXACT verbatim row text + key footnote reference",
      "biomass_feedstock": {
        "feedstock_name": "Not Reported",
        "feedstock_class": "Not Reported",
        "particle_size": "Not Reported",
        "lignin_content_raw": "Not Reported",
        "lignin_content_wt_pct": null,
        "cellulose_wt_pct": null,
        "hemicellulose_wt_pct": null,
        "s_g_ratio": null,
        "composition_notes": "Not Reported"
      },
      "pretreatment": {
        "pretreatment_applied": false,
        "technique": "Not Reported",
        "solvent_or_chemical": "Not Reported",
        "temperature_c": null,
        "duration_h": null,
        "severity_factor": null,
        "pretreatment_delignification_pct": null
      },
      "catalyst_properties": {
        "catalyst_name": "Not Reported",
        "active_metal": "Not Reported",
        "catalyst_type": "Not Reported",
        "support_material": "Not Reported",
        "metal_loading_raw": "Not Reported",
        "metal_loading_wt_pct": null,
        "acid_cocatalyst_or_additive": "Not Reported",
        "preparation_method": "Not Reported"
      },
      "reaction_conditions": {
        "temperature_raw": "Not Reported",
        "temperature_c": null,
        "gas_atmosphere": "Not Reported",
        "pressure_raw": "Not Reported",
        "pressure_mpa": null,
        "hydrogen_donor": "Not Reported",
        "solvent_composition": "Not Reported",
        "reaction_time_raw": "Not Reported",
        "reaction_time_h": null,
        "catalyst_to_biomass_ratio_raw": "Not Reported",
        "catalyst_to_biomass_ratio": null
      },
      "reactor_configuration": {
        "reactor_type": "Not Reported",
        "operating_mode": "Not Reported",
        "reactor_volume_raw": "Not Reported",
        "reactor_volume_ml": null
      },
      "experimental_outcomes": {
        "lignin_oil_yield_raw": "Not Reported",
        "lignin_oil_yield_val": null,
        "monomer_yield_raw": "Not Reported",
        "monomer_yield_val": null,
        "yield_basis": "Not Reported",
        "product_selectivity_raw": "Not Reported",
        "selectivity_basis": "Not Reported",
        "lignin_conversion_pct": null,
        "delignification_pct": null,
        "carbohydrate_retention": "Not Reported",
        "product_distribution": "Not Reported"
      }
    }
  ]
}"""

_METHODS_SYSTEM = """You are a rigorous biomass/lignin/RCF data curator performing Pass 1 (Experimental Methods Card extraction).
Rules:
1. Extract ONLY facts explicitly stated in the provided text. Never invent or guess values.
2. Missing strings MUST be "Not Reported"; missing numbers MUST be null.
3. Explicitly distinguish pretreatment_applied=false ("None (native milled/sieved lignin-first RCF)") from chemical/microwave/organosolv pretreatment (pretreatment_applied=true).
4. Capture exact yield/selectivity calculation formulas and bases verbatim (e.g., "wt% initial acid-insoluble lignin (AIL)", "wt% Klason lignin", "wt% dry biomass").
5. Return ONLY a JSON object matching the exact keys provided."""

_TABLE_BATCH_ROWS = 4

_COMPACT_TABLE_EXTRACT_TEMPLATE = """{
  "records": [
    {
      "source_element": "Table 1, Entry 1",
      "page_number": 3,
      "section": "Results & Discussion",
      "methods_cross_ref": "Experimental Section; Table 1 footnote [a]",
      "verbatim_evidence": "Exact row values + short note",
      "overrides": {
        "gas_atmosphere": "H2",
        "pressure_raw": "30 bar",
        "reaction_time_raw": "0 h",
        "solvent_composition": "Not Reported",
        "acid_cocatalyst_or_additive": "Not Reported",
        "temperature_raw": "Not Reported",
        "catalyst_name": "Not Reported",
        "active_metal": "Not Reported",
        "catalyst_type": "Not Reported",
        "support_material": "Not Reported",
        "metal_loading_raw": "Not Reported",
        "catalyst_to_biomass_ratio_raw": "Not Reported",
        "hydrogen_donor": "Not Reported",
        "feedstock_name": "Not Reported",
        "reactor_type": "Not Reported",
        "operating_mode": "Not Reported",
        "reactor_volume_raw": "Not Reported",
        "pretreatment_applied": null,
        "pretreatment_technique": "Not Reported"
      },
      "experimental_outcomes": {
        "lignin_oil_yield_raw": "40 ± 6 wt%",
        "lignin_oil_yield_val": 40.0,
        "monomer_yield_raw": "14.6 ± 3.7 wt%",
        "monomer_yield_val": 14.6,
        "yield_basis": "wt% initial acid-insoluble lignin (AIL)",
        "product_selectivity_raw": "Not Reported",
        "selectivity_basis": "Not Reported",
        "lignin_conversion_pct": null,
        "delignification_pct": null,
        "carbohydrate_retention": "C5: 84 ± 6 wt%, C6: 85 ± 3 wt% (wrt initial C5/C6)",
        "product_distribution": "C5, C6 derivatives: 3.3 ± 0.3 wt%"
      }
    }
  ]
}"""

_TABLE_SYSTEM = """You are a rigorous biomass/lignin/RCF data curator performing Pass 2 (Table-Aware Compact Experiment-Level Extraction).
Rules:
1. Extract ONLY the requested entry/row range from the table as SEPARATE objects in `records` (never merge rows).
2. Put ONLY row-specific parameters inside `overrides` (leave fields matching PaperMethodsCard as "Not Reported" or null so Python inherits them deterministically — never overwrite table-specific values!).
3. NEVER invent or infer missing values — use "Not Reported" for missing strings and null for missing numbers.
4. Keep every *_raw string verbatim (e.g., "30 bar", "0 h", "25.2 ± 3.1 wt%") and state exact yield_basis / selectivity_basis from footnotes (never conflate bases).
5. Note on "0 h": keep "0 h" verbatim (reaction halted upon reaching setpoint, typically 40 min heat-up if stated in caption/footnote).
6. Every record MUST include exact source_element (e.g., "Table 1, Entry 2"), page_number, methods_cross_ref, and verbatim_evidence.
7. Return ONLY a JSON object matching the exact keys provided."""


class _RowOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gas_atmosphere: str = NOT_REPORTED
    pressure_raw: str = NOT_REPORTED
    reaction_time_raw: str = NOT_REPORTED
    solvent_composition: str = NOT_REPORTED
    acid_cocatalyst_or_additive: str = NOT_REPORTED
    temperature_raw: str = NOT_REPORTED
    catalyst_name: str = NOT_REPORTED
    active_metal: str = NOT_REPORTED
    catalyst_type: str = NOT_REPORTED
    support_material: str = NOT_REPORTED
    metal_loading_raw: str = NOT_REPORTED
    catalyst_to_biomass_ratio_raw: str = NOT_REPORTED
    hydrogen_donor: str = NOT_REPORTED
    feedstock_name: str = NOT_REPORTED
    reactor_type: str = NOT_REPORTED
    operating_mode: str = NOT_REPORTED
    reactor_volume_raw: str = NOT_REPORTED
    pretreatment_applied: bool | None = None
    pretreatment_technique: str = NOT_REPORTED


class _DraftExperimentRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_element: str = NOT_REPORTED
    page_number: int | None = None
    section: str = "Results & Discussion"
    methods_cross_ref: str = NOT_REPORTED
    verbatim_evidence: str = NOT_REPORTED
    overrides: _RowOverrides = Field(default_factory=_RowOverrides)
    experimental_outcomes: ExperimentalOutcomes = Field(default_factory=ExperimentalOutcomes)


class _DraftTableBundleResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[_DraftExperimentRow] = Field(default_factory=list)


class _DraftMethodsCardPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paper_title: str = NOT_REPORTED
    doi: str = NOT_REPORTED
    year: int | None = None
    biomass_feedstock: BiomassFeedstock = Field(default_factory=BiomassFeedstock)
    pretreatment: Pretreatment = Field(default_factory=Pretreatment)
    catalyst_properties: CatalystProperties = Field(default_factory=CatalystProperties)
    baseline_reaction_conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    reactor_configuration: ReactorConfiguration = Field(default_factory=ReactorConfiguration)
    yield_calculation_formula: str = NOT_REPORTED
    default_yield_basis: str = NOT_REPORTED
    selectivity_calculation_formula: str = NOT_REPORTED
    default_selectivity_basis: str = NOT_REPORTED
    applies_broadly: bool = True
    methods_page_refs: list[int] = Field(default_factory=list)
    methods_verbatim_excerpt: str = NOT_REPORTED


def _repair_wiley_pm(text: str) -> str:
    return _WILEY_PM_RE.sub(r"\1 ± \2", text)


def _extract_page_footnotes_text(page_text: str) -> list[str]:
    """Recover bracketed Wiley footnotes ``[a] ... [b] ...`` from raw PyMuPDF page text."""
    if not page_text:
        return []
    cleaned = _repair_wiley_pm(page_text)
    m = _FOOTNOTE_BLOCK_START_RE.search(cleaned)
    if not m:
        return []
    tail = re.sub(r"\s+", " ", cleaned[m.start() : m.start() + 2600]).strip()
    return [tail] if tail else []


def _extract_page_table_region(page_text: str) -> str:
    """Return raw page text starting near ``Table N`` / ``[a]`` to disambiguate merged Docling rows."""
    if not page_text:
        return ""
    cleaned = _repair_wiley_pm(page_text)
    t_match = re.search(r"\bTable\s+\d+\s*[.:]", cleaned)
    if t_match:
        return cleaned[t_match.start() : t_match.start() + 4500].strip()
    m = _FOOTNOTE_BLOCK_START_RE.search(cleaned)
    if m:
        return cleaned[max(0, m.start() - 1200) : m.start() + 2600].strip()
    return ""


def build_atomic_table_bundle(table: LinkedTable, parsed_doc: ParsedDocument) -> dict[str, Any]:
    """Bundle table caption + headers + rows + footnotes + raw page disambiguation."""
    page_txt = parsed_doc.page_texts.get(table.page_number, "") or parsed_doc.page_texts.get(
        str(table.page_number), ""  # type: ignore[arg-type]
    )
    recovered_fns = _extract_page_footnotes_text(page_txt)
    all_footnotes = list(dict.fromkeys([_repair_wiley_pm(fn) for fn in table.footnotes] + recovered_fns))

    label = table.label
    if label == NOT_REPORTED:
        cap_m = re.search(r"\b(Table\s+[A-Z]?\d+(?:\.\d+)?)\b", f"{table.markdown} {page_txt}")
        if cap_m:
            label = cap_m.group(1)

    caption = _repair_wiley_pm(table.caption)
    if caption == NOT_REPORTED and page_txt:
        cm = re.search(r"(Table\s+[A-Z]?\d+(?:\.\d+)?\s*[.:][^\n]{10,260})", _repair_wiley_pm(page_txt))
        if cm:
            caption = cm.group(1).strip()

    return {
        "table_id": table.table_id,
        "label": label,
        "page_number": table.page_number,
        "caption": caption,
        "markdown": _repair_wiley_pm(table.markdown),
        "footnotes": all_footnotes,
        "raw_page_excerpt": _extract_page_table_region(page_txt),
        "referencing_snippets": [_repair_wiley_pm(s) for s in table.referencing_snippets[:4]],
    }


def extract_methods_card(
    parsed_doc: ParsedDocument,
    pre_doc: PreprocessedDocument,
    llm_client: FreeTierLLMClient,
    *,
    max_tokens: int = 8192,
) -> PaperMethodsCard:
    """Pass 1: Extract structured ``PaperMethodsCard`` from Experimental / Methods."""
    methods_chunks = [c for c in pre_doc.chunks if c.canonical_section == "Experimental Methods"]
    abstract_chunks = [c for c in pre_doc.chunks if c.canonical_section == "Abstract"]
    intro_tail = [c for c in pre_doc.chunks if c.canonical_section == "Introduction"][-1:]
    # Include table footnotes mentioning biomass/catalyst/reactor/yield formulas
    footnote_hints = []
    for lt in pre_doc.linked_tables:
        bundle = build_atomic_table_bundle(lt, parsed_doc)
        if bundle["footnotes"]:
            footnote_hints.append(f"[{bundle['label']}, p.{bundle['page_number']} footnotes]\n" + " ".join(bundle["footnotes"])[:1500])

    parts: list[str] = []
    if abstract_chunks:
        parts.append("[Abstract]\n" + "\n\n".join(_repair_wiley_pm(c.text) for c in abstract_chunks[:2]))
    if methods_chunks:
        parts.append(
            "[Experimental / Materials & Methods]\n"
            + "\n\n".join(f"(Page {c.page_start})\n{_repair_wiley_pm(c.text)}" for c in methods_chunks[:12])
        )
    elif intro_tail:
        parts.append("[Intro Context]\n" + _repair_wiley_pm(intro_tail[0].text))
    if footnote_hints:
        parts.append("[Table Footnote Formulas & Shared Conditions]\n" + "\n\n".join(footnote_hints))

    # Also grab raw Experimental Section page text if chunker only caught brief slice
    if len(methods_chunks) < 2:
        for pg_no in sorted(parsed_doc.page_texts.keys()):
            pt = _repair_wiley_pm(parsed_doc.page_texts[pg_no])
            if re.search(r"\b(?:experimental\s+section|materials?\s+and\s+methods)\b", pt, re.I):
                parts.append(f"[Raw Experimental Page p.{pg_no}]\n{pt[:4500]}")

    source_text = "\n\n".join(parts)[:18000]
    prompt = (
        f"Paper ID: {pre_doc.paper_id}\n"
        f"Title: {pre_doc.title}\n"
        f"DOI: {pre_doc.doi}\n"
        f"Year: {pre_doc.publication_year}\n\n"
        f"Source Text:\n{source_text}\n\n"
        "Return ONLY a JSON object matching this exact structure:\n"
        f"{_METHODS_CARD_PROMPT_TEMPLATE}"
    )

    draft, _ = llm_client.generate_structured(
        prompt=prompt,
        schema=_DraftMethodsCardPayload,
        system_prompt=_METHODS_SYSTEM,
        max_tokens=max_tokens,
        prompt_version="methods_card_v1",
    )
    pages = sorted(set(draft.methods_page_refs or [c.page_start for c in methods_chunks] or [1]))
    return PaperMethodsCard(
        paper_id=pre_doc.paper_id,
        paper_title=pre_doc.title,
        doi=pre_doc.doi,
        year=pre_doc.publication_year,
        biomass_feedstock=draft.biomass_feedstock,
        pretreatment=draft.pretreatment,
        catalyst_properties=draft.catalyst_properties,
        baseline_reaction_conditions=draft.baseline_reaction_conditions,
        reactor_configuration=draft.reactor_configuration,
        yield_calculation_formula=draft.yield_calculation_formula,
        default_yield_basis=draft.default_yield_basis,
        selectivity_calculation_formula=draft.selectivity_calculation_formula,
        default_selectivity_basis=draft.default_selectivity_basis,
        applies_broadly=draft.applies_broadly,
        methods_page_refs=pages,
        methods_verbatim_excerpt=draft.methods_verbatim_excerpt,
    )


def _grounding_check(rec: ExperimentRecord) -> ExperimentRecord:
    """Validate mandatory provenance fields; flag missing grounding transparently."""
    flags = list(rec.provenance.validation_flags)
    missing: list[str] = []
    if rec.provenance.doi == NOT_REPORTED:
        missing.append("doi")
    if rec.provenance.page_number < 1:
        missing.append("page_number")
    if rec.provenance.source_element == NOT_REPORTED:
        missing.append("source_element")
    if rec.provenance.verbatim_evidence == NOT_REPORTED:
        missing.append("verbatim_evidence")
    if missing:
        rec.provenance.grounded = False
        flags.append(f"Missing mandatory provenance field(s): {', '.join(missing)}")
    else:
        rec.provenance.grounded = True

    out = rec.experimental_outcomes
    if (out.lignin_oil_yield_val is not None or out.monomer_yield_val is not None) and out.yield_basis == NOT_REPORTED:
        flags.append("Yield reported without explicit yield_basis.")
    rec.provenance.validation_flags = list(dict.fromkeys(flags))
    return rec


def _pick(override_val: str, default_val: str) -> str:
    return override_val if override_val and override_val != NOT_REPORTED else default_val


def _merge_row_with_methods(
    row: _DraftExperimentRow,
    methods: PaperMethodsCard,
) -> tuple[BiomassFeedstock, Pretreatment, CatalystProperties, ReactionConditions, ReactorConfiguration, ExperimentalOutcomes]:
    """Deterministically apply row-specific overrides on top of ``PaperMethodsCard``."""
    ov = row.overrides
    bf = methods.biomass_feedstock.model_copy(
        update={"feedstock_name": _pick(ov.feedstock_name, methods.biomass_feedstock.feedstock_name)}
    )
    pt = methods.pretreatment.model_copy(
        update={
            "pretreatment_applied": (
                ov.pretreatment_applied
                if ov.pretreatment_applied is not None
                else methods.pretreatment.pretreatment_applied
            ),
            "technique": _pick(ov.pretreatment_technique, methods.pretreatment.technique),
        }
    )
    cp = methods.catalyst_properties.model_copy(
        update={
            "catalyst_name": _pick(ov.catalyst_name, methods.catalyst_properties.catalyst_name),
            "active_metal": _pick(ov.active_metal, methods.catalyst_properties.active_metal),
            "catalyst_type": _pick(ov.catalyst_type, methods.catalyst_properties.catalyst_type),
            "support_material": _pick(ov.support_material, methods.catalyst_properties.support_material),
            "metal_loading_raw": _pick(ov.metal_loading_raw, methods.catalyst_properties.metal_loading_raw),
            "acid_cocatalyst_or_additive": _pick(
                ov.acid_cocatalyst_or_additive,
                methods.catalyst_properties.acid_cocatalyst_or_additive,
            ),
        }
    )
    # Note: if override specifies a different metal_loading_raw, clear inherited float so normalizer re-parses it!
    if ov.metal_loading_raw != NOT_REPORTED:
        cp.metal_loading_wt_pct = None

    brc = methods.baseline_reaction_conditions
    rc = brc.model_copy(
        update={
            "temperature_raw": _pick(ov.temperature_raw, brc.temperature_raw),
            "gas_atmosphere": _pick(ov.gas_atmosphere, brc.gas_atmosphere),
            "pressure_raw": _pick(ov.pressure_raw, brc.pressure_raw),
            "hydrogen_donor": _pick(ov.hydrogen_donor, brc.hydrogen_donor),
            "solvent_composition": _pick(ov.solvent_composition, brc.solvent_composition),
            "reaction_time_raw": _pick(ov.reaction_time_raw, brc.reaction_time_raw),
            "catalyst_to_biomass_ratio_raw": _pick(
                ov.catalyst_to_biomass_ratio_raw, brc.catalyst_to_biomass_ratio_raw
            ),
        }
    )
    if ov.temperature_raw != NOT_REPORTED:
        rc.temperature_c = None
    if ov.pressure_raw != NOT_REPORTED:
        rc.pressure_mpa = None
    if ov.reaction_time_raw != NOT_REPORTED:
        rc.reaction_time_h = None
    if ov.catalyst_to_biomass_ratio_raw != NOT_REPORTED:
        rc.catalyst_to_biomass_ratio = None

    rx = methods.reactor_configuration.model_copy(
        update={
            "reactor_type": _pick(ov.reactor_type, methods.reactor_configuration.reactor_type),
            "operating_mode": _pick(ov.operating_mode, methods.reactor_configuration.operating_mode),
            "reactor_volume_raw": _pick(ov.reactor_volume_raw, methods.reactor_configuration.reactor_volume_raw),
        }
    )
    if ov.reactor_volume_raw != NOT_REPORTED:
        rx.reactor_volume_ml = None

    out = row.experimental_outcomes.model_copy()
    if out.yield_basis == NOT_REPORTED and methods.default_yield_basis != NOT_REPORTED:
        out.yield_basis = methods.default_yield_basis
    if out.selectivity_basis == NOT_REPORTED and methods.default_selectivity_basis != NOT_REPORTED:
        out.selectivity_basis = methods.default_selectivity_basis
    return bf, pt, cp, rc, rx, out


def extract_experiments_from_table(
    table: LinkedTable,
    methods_card: PaperMethodsCard,
    pre_doc: PreprocessedDocument,
    parsed_doc: ParsedDocument,
    llm_client: FreeTierLLMClient,
    *,
    start_exp_index: int = 1,
    max_tokens: int = 8192,
) -> list[ExperimentRecord]:
    """Pass 2: Extract 1 ``ExperimentRecord`` per row in compact batches of 4 rows."""
    bundle = build_atomic_table_bundle(table, parsed_doc)
    footnotes_txt = "\n".join(bundle["footnotes"]) if bundle["footnotes"] else "None"
    snippets_txt = "\n".join(f"- {s}" for s in bundle["referencing_snippets"]) or "None"
    total_rows = max(1, len(table.rows))
    records: list[ExperimentRecord] = []

    for batch_start in range(0, total_rows, _TABLE_BATCH_ROWS):
        batch_end = min(batch_start + _TABLE_BATCH_ROWS, total_rows)
        # Keep batch small so thinking models never truncate JSON
        entry_range_label = f"Entries/Rows {batch_start + 1} to {batch_end} (of {total_rows} total rows)"
        batch_rows_md = ""
        if table.headers and table.rows:
            slice_rows = table.rows[batch_start:batch_end]
            batch_rows_md = "\n".join(
                [
                    "| " + " | ".join(table.headers) + " |",
                    "| " + " | ".join("---" for _ in table.headers) + " |",
                    *("| " + " | ".join(_repair_wiley_pm(c) for c in r) + " |" for r in slice_rows),
                ]
            )
        else:
            batch_rows_md = bundle["markdown"]

        prompt = (
            f"Paper ID: {pre_doc.paper_id}\n"
            f"Title: {pre_doc.title}\n"
            f"DOI: {pre_doc.doi}\n"
            f"Year: {pre_doc.publication_year}\n\n"
            f"Pass 1 PaperMethodsCard (shared baseline — do NOT duplicate unchanged values; use overrides only for row-specific values!):\n"
            f"Feedstock={methods_card.biomass_feedstock.feedstock_name} | Catalyst={methods_card.catalyst_properties.catalyst_name} | "
            f"T={methods_card.baseline_reaction_conditions.temperature_raw} | Gas={methods_card.baseline_reaction_conditions.gas_atmosphere} | "
            f"P={methods_card.baseline_reaction_conditions.pressure_raw} | Solvent={methods_card.baseline_reaction_conditions.solvent_composition} | "
            f"Cat:Biomass={methods_card.baseline_reaction_conditions.catalyst_to_biomass_ratio_raw} | "
            f"Default yield_basis={methods_card.default_yield_basis}\n\n"
            f"Atomic Table Bundle: {bundle['label']} (Page {bundle['page_number']})\n"
            f"EXTRACT ONLY: {entry_range_label}\n"
            f"Caption: {bundle['caption']}\n\n"
            f"Target Row Slice:\n{batch_rows_md}\n\n"
            f"Full Docling Table (for context if row 1 merged with header):\n{bundle['markdown'][:2200]}\n\n"
            f"Table Footnotes (contains [a]-[f] temperatures, solvent, pressure, catalyst & yield basis!):\n{footnotes_txt[:2400]}\n\n"
            f"Raw Page Text Excerpt (disambiguates merged Row 1 / ± errors):\n{bundle['raw_page_excerpt'][:2600]}\n\n"
            f"Nearby Results Prose:\n{snippets_txt}\n\n"
            f"Return ONLY JSON matching this compact schema ({batch_end - batch_start} records for {entry_range_label}):\n"
            f"{_COMPACT_TABLE_EXTRACT_TEMPLATE}"
        )

        draft, _ = llm_client.generate_structured(
            prompt=prompt,
            schema=_DraftTableBundleResponse,
            system_prompt=_TABLE_SYSTEM,
            max_tokens=max_tokens,
            prompt_version="table_exp_extract_v3_compact",
        )

        for local_idx, row in enumerate(draft.records):
            row_idx = batch_start + local_idx
            exp_num = start_exp_index + len(records)
            exp_id = f"{pre_doc.paper_id}_EXP_{exp_num:03d}"
            src_el = (
                row.source_element
                if row.source_element != NOT_REPORTED
                else f"{bundle['label']}, Entry {row_idx + 1}"
            )
            bf, pt, cp, rc, rx, out = _merge_row_with_methods(row, methods_card)
            rec = ExperimentRecord(
                experiment_id=exp_id,
                provenance=ExperimentProvenance(
                    paper_id=pre_doc.paper_id,
                    paper_title=pre_doc.title,
                    doi=pre_doc.doi,
                    year=pre_doc.publication_year,
                    section=row.section or "Results & Discussion",
                    page_number=int(bundle["page_number"]),
                    source_element=src_el,
                    methods_cross_ref=row.methods_cross_ref,
                    verbatim_evidence=row.verbatim_evidence,
                    source_table_id=table.table_id,
                    source_row_index=row_idx,
                ),
                biomass_feedstock=bf,
                pretreatment=pt,
                catalyst_properties=cp,
                reaction_conditions=rc,
                reactor_configuration=rx,
                experimental_outcomes=out,
            )
            rec = normalize_experiment_record(rec)
            rec = _grounding_check(rec)
            records.append(rec)
    return records


def flatten_to_dataset_row(rec: ExperimentRecord) -> dict[str, Any]:
    """Flatten a 6-category ``ExperimentRecord`` into a Pandas/CSV row."""
    p = rec.provenance
    bf = rec.biomass_feedstock
    pt = rec.pretreatment
    cp = rec.catalyst_properties
    rc = rec.reaction_conditions
    rx = rec.reactor_configuration
    eo = rec.experimental_outcomes
    return {
        "experiment_id": rec.experiment_id,
        "paper_id": p.paper_id,
        "paper_title": p.paper_title,
        "doi": p.doi,
        "year": p.year,
        "section": p.section,
        "page_number": p.page_number,
        "source_element": p.source_element,
        "methods_cross_ref": p.methods_cross_ref,
        "verbatim_evidence": p.verbatim_evidence,
        "grounded": p.grounded,
        "validation_flags": "; ".join(p.validation_flags),
        # Category 1: Biomass
        "feedstock_name": bf.feedstock_name,
        "feedstock_class": bf.feedstock_class,
        "particle_size": bf.particle_size,
        "lignin_content_raw": bf.lignin_content_raw,
        "lignin_content_wt_pct": bf.lignin_content_wt_pct,
        "cellulose_wt_pct": bf.cellulose_wt_pct,
        "hemicellulose_wt_pct": bf.hemicellulose_wt_pct,
        "s_g_ratio": bf.s_g_ratio,
        # Category 2: Pretreatment
        "pretreatment_applied": pt.pretreatment_applied,
        "pretreatment_technique": pt.technique,
        "pretreatment_solvent_or_chemical": pt.solvent_or_chemical,
        "pretreatment_temperature_c": pt.temperature_c,
        "pretreatment_duration_h": pt.duration_h,
        "severity_factor": pt.severity_factor,
        "pretreatment_delignification_pct": pt.pretreatment_delignification_pct,
        # Category 3: Catalyst
        "catalyst_name": cp.catalyst_name,
        "active_metal": cp.active_metal,
        "catalyst_type": cp.catalyst_type,
        "support_material": cp.support_material,
        "metal_loading_raw": cp.metal_loading_raw,
        "metal_loading_wt_pct": cp.metal_loading_wt_pct,
        "acid_cocatalyst_or_additive": cp.acid_cocatalyst_or_additive,
        "preparation_method": cp.preparation_method,
        # Category 4: Reaction Conditions
        "temperature_raw": rc.temperature_raw,
        "temperature_c": rc.temperature_c,
        "gas_atmosphere": rc.gas_atmosphere,
        "pressure_raw": rc.pressure_raw,
        "pressure_mpa": rc.pressure_mpa,
        "hydrogen_donor": rc.hydrogen_donor,
        "solvent_composition": rc.solvent_composition,
        "reaction_time_raw": rc.reaction_time_raw,
        "reaction_time_h": rc.reaction_time_h,
        "catalyst_to_biomass_ratio_raw": rc.catalyst_to_biomass_ratio_raw,
        "catalyst_to_biomass_ratio": rc.catalyst_to_biomass_ratio,
        # Category 5: Reactor
        "reactor_type": rx.reactor_type,
        "operating_mode": rx.operating_mode,
        "reactor_volume_raw": rx.reactor_volume_raw,
        "reactor_volume_ml": rx.reactor_volume_ml,
        # Category 6: Outcomes
        "lignin_oil_yield_raw": eo.lignin_oil_yield_raw,
        "lignin_oil_yield_val": eo.lignin_oil_yield_val,
        "monomer_yield_raw": eo.monomer_yield_raw,
        "monomer_yield_val": eo.monomer_yield_val,
        "yield_basis": eo.yield_basis,
        "product_selectivity_raw": eo.product_selectivity_raw,
        "selectivity_basis": eo.selectivity_basis,
        "lignin_conversion_pct": eo.lignin_conversion_pct,
        "delignification_pct": eo.delignification_pct,
        "carbohydrate_retention": eo.carbohydrate_retention,
        "product_distribution": eo.product_distribution,
    }


def save_extracted_outputs(
    records: Sequence[ExperimentRecord],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write ``data/extracted/experiments.jsonl`` and ``experiments_dataset.csv``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "experiments.jsonl"
    csv_path = output_dir / "experiments_dataset.csv"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    rows = [flatten_to_dataset_row(r) for r in records]
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return jsonl_path, csv_path


def run_two_pass_extraction(
    parsed_doc: ParsedDocument,
    *,
    settings: Settings | None = None,
    llm_client: FreeTierLLMClient | None = None,
) -> tuple[PaperMethodsCard, list[ExperimentRecord], PreprocessedDocument]:
    """Execute full Pass 1 + Pass 2 extraction for one parsed scientific paper."""
    cfg = settings or get_settings()
    pre_doc = preprocess_and_chunk_document(parsed_doc)
    owns_llm = llm_client is None
    client = llm_client or FreeTierLLMClient(
        settings=cfg,
        providers=build_default_providers(cfg),
    )
    try:
        methods_card = extract_methods_card(parsed_doc, pre_doc, client)
        all_records: list[ExperimentRecord] = []
        exp_tables = [t for t in pre_doc.linked_tables if _EXP_TABLE_CUE_RE.search(f"{t.label} {t.caption} {' '.join(t.headers)} {t.markdown[:300]}")]
        next_idx = 1
        for tbl in exp_tables:
            rows = extract_experiments_from_table(
                tbl,
                methods_card,
                pre_doc,
                parsed_doc,
                client,
                start_exp_index=next_idx,
            )
            all_records.extend(rows)
            next_idx += len(rows)
        return methods_card, all_records, pre_doc
    finally:
        if owns_llm:
            client.close()
