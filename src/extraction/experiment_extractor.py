"""Module 6: Two-stage Table-First + Methods-Linking Structured Experimental Extractor.

Workflow:
- **Stage 1 (Table-First):** Iterates through each experimental table in a parsed
  paper (with caption, footnotes, and referencing Results snippets) and extracts
  every experimental run row as its own ``ExperimentRecord``. Papers with no
  experimental tables fall back to extracting distinct runs from Results prose.
- **Stage 2 (Methods-Linking):** Extracts shared study-level defaults from the
  Experimental / Materials section and fills ONLY ``"Not Reported"`` fields on
  Stage 1 records when Methods explicitly applies to those runs. Never overwrites
  table-specific values.
- **Validation & Auditing:** Strict Pydantic v2 validation, unit-family checking,
  yield/selectivity basis auditing, numeric grounding against source text, and
  non-merging deduplication preserving separate runs as separate rows.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.llm.client import FreeTierLLMClient, build_extraction_providers
from src.preprocessing.chunker import preprocess_and_chunk_document
from src.schemas.chunk import LinkedTable, PreprocessedDocument
from src.schemas.document import NOT_REPORTED, ParsedDocument
from src.schemas.experiment import (
    BiomassInfo,
    CatalystInfo,
    ExperimentalOutcomes,
    ExperimentProvenance,
    ExperimentRecord,
    ExtractionFileSummary,
    MeasuredValue,
    PaperMethodsContext,
    PretreatmentInfo,
    ReactionConditions,
)

logger = logging.getLogger(__name__)

_EXP_TABLE_CUE_RE = re.compile(
    r"\b(?:catalyst|run|entry|rcf|yield|monomer|lignin\s+oil|delignif|conversion|"
    r"selectivity|temperature|pressure|solvent|biomass|feedstock|ru/c|pd/c|pt/c|ni/)\b",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")

# Conservative unit-family validation to catch obvious unit hallucinations
_TEMP_UNITS_OK = ("°c", "c", "k", "°f", "f", "deg c", "celsius", "kelvin")
_PRESSURE_UNITS_OK = ("mpa", "bar", "psi", "atm", "kpa", "pa")
_DURATION_UNITS_OK = ("h", "hr", "hrs", "hour", "hours", "min", "mins", "minute", "minutes", "s", "sec", "d", "day")
_PCT_UNITS_OK = ("%", "wt%", "wt %", "mol%", "c-mol%", "vol%", "area%")

_STAGE1_SYSTEM_PROMPT = """You are a meticulous scientific data curator extracting structured experimental records for biomass valorization, lignin depolymerization, and reductive catalytic fractionation (RCF).

Non-negotiable rules:
1. Extract EVERY distinct experimental run/row in the provided table (or Results prose) as a SEPARATE object in `records`. NEVER merge multiple runs.
2. NEVER invent, guess, or impute missing values. Use "Not Reported" for any unavailable value, unit, or basis.
3. For every numerical parameter/outcome, populate {"value": ..., "unit": ..., "basis": ...} preserving exact reported numbers/ranges and units (e.g., "4.0", "MPa H2", "cold pressure"; "44.2", "wt%", "wt% on Klason lignin").
4. For yields, selectivity, delignification, and conversion, explicitly state `basis` ONLY if stated in the column header, caption, footnotes, or nearby prose; otherwise set `basis` to "Not Reported".
5. Copy `supporting_text` verbatim from the provided table row or prose sentence.
6. Do NOT fill in study-level defaults that are absent from the provided table/caption/footnotes/snippets — Stage 2 handles Methods linking separately.
"""

_STAGE2_SYSTEM_PROMPT = """You extract shared study-level experimental defaults from the Experimental / Materials & Methods section of a scientific biomass/lignin/RCF paper.

Non-negotiable rules:
1. Extract ONLY parameters explicitly stated in the provided Methods text (plus Abstract only where noted). Use "Not Reported" for anything absent.
2. Set `applies_to_all_runs` to true ONLY if the paper uses a shared baseline setup (e.g., same feedstock, batch autoclave, baseline pressure/time/solvent) applicable across screening runs; if multiple incompatible experimental setups exist without a single baseline, set `applies_to_all_runs` to false and explain in `scope_note`.
3. Never invent or extrapolate values, units, or calculation bases.
4. Copy a concise verbatim `methods_supporting_text` excerpt covering the key shared conditions.
"""


class _DraftRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_label: str = NOT_REPORTED
    source_row_index: int | None = None
    biomass: BiomassInfo = Field(default_factory=BiomassInfo)
    pretreatment: PretreatmentInfo = Field(default_factory=PretreatmentInfo)
    catalyst: CatalystInfo = Field(default_factory=CatalystInfo)
    reaction_conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    outcomes: ExperimentalOutcomes = Field(default_factory=ExperimentalOutcomes)
    page_number: int | None = None
    table_or_figure_ref: str = NOT_REPORTED
    supporting_text: str = Field(min_length=1)


class _DraftRunsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[_DraftRun] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _looks_like_experimental_table(table: LinkedTable) -> bool:
    blob = " ".join([table.label, table.caption, *table.headers, *table.footnotes])
    return bool(_EXP_TABLE_CUE_RE.search(blob))


def _unit_matches_family(unit: str, allowed: tuple[str, ...]) -> bool:
    low = unit.lower().strip()
    if low == NOT_REPORTED.lower():
        return True
    return any(token in low for token in allowed)


def _numbers_grounded_in_text(value_str: str, source_blob: str) -> list[str]:
    """Return numeric tokens in ``value_str`` missing from ``source_blob``."""
    if value_str == NOT_REPORTED:
        return []
    missing: list[str] = []
    hay = source_blob.replace(",", "")
    for num in _NUMBER_TOKEN_RE.findall(value_str.replace(",", "")):
        if num not in hay:
            # Allow matching "5" against "5.0" or vice versa
            alt = f"{num}.0" if "." not in num else num.rstrip("0").rstrip(".")
            if alt not in hay:
                missing.append(num)
    return missing


def validate_experiment_record(
    record: ExperimentRecord,
    source_blob: str,
    methods_blob: str = "",
) -> ExperimentRecord:
    """Audit units, yield/selectivity bases, and numeric grounding on one record."""
    flags = list(record.provenance.validation_flags)
    combined_source = f"{source_blob}\n{record.provenance.supporting_text}\n{methods_blob}"

    unit_checks: list[tuple[str, MeasuredValue, tuple[str, ...]]] = [
        ("reaction_conditions.temperature", record.reaction_conditions.temperature, _TEMP_UNITS_OK),
        ("pretreatment.temperature", record.pretreatment.temperature, _TEMP_UNITS_OK),
        ("reaction_conditions.h2_pressure_or_atmosphere", record.reaction_conditions.h2_pressure_or_atmosphere, _PRESSURE_UNITS_OK),
        ("reaction_conditions.reaction_duration", record.reaction_conditions.reaction_duration, _DURATION_UNITS_OK),
        ("pretreatment.duration", record.pretreatment.duration, _DURATION_UNITS_OK),
        ("outcomes.lignin_oil_yield", record.outcomes.lignin_oil_yield, _PCT_UNITS_OK),
        ("outcomes.monomer_yield", record.outcomes.monomer_yield, _PCT_UNITS_OK),
        ("outcomes.product_selectivity", record.outcomes.product_selectivity, _PCT_UNITS_OK),
        ("outcomes.delignification_pct", record.outcomes.delignification_pct, _PCT_UNITS_OK),
        ("outcomes.lignin_conversion", record.outcomes.lignin_conversion, _PCT_UNITS_OK),
    ]

    for field_name, mv, allowed in unit_checks:
        if not mv.is_reported:
            continue
        if not _unit_matches_family(mv.unit, allowed):
            flags.append(f"Unexpected unit for {field_name}: {mv.unit!r} (value={mv.value!r}).")
        ungrounded = _numbers_grounded_in_text(mv.value, combined_source)
        if ungrounded:
            flags.append(
                f"Ungrounded numeric token(s) {ungrounded} in {field_name}={mv.value!r}."
            )

    # Basis requirement check on yield / selectivity / delignification / conversion outcomes
    outcome_basis_checks: list[tuple[str, MeasuredValue]] = [
        ("outcomes.lignin_oil_yield", record.outcomes.lignin_oil_yield),
        ("outcomes.monomer_yield", record.outcomes.monomer_yield),
        ("outcomes.product_selectivity", record.outcomes.product_selectivity),
        ("outcomes.delignification_pct", record.outcomes.delignification_pct),
        ("outcomes.lignin_conversion", record.outcomes.lignin_conversion),
    ]
    for field_name, mv in outcome_basis_checks:
        if mv.is_reported and mv.basis == NOT_REPORTED:
            flags.append(f"Missing calculation basis for {field_name} ({mv.format_value_unit()}).")

    # Deduplicate flags preserving order
    deduped = list(dict.fromkeys(flags))
    record.provenance.validation_flags = deduped
    return record


def _merge_measured(
    target: MeasuredValue,
    default: MeasuredValue,
    field_path: str,
    linked_fields: list[str],
    *,
    fallback_basis: str = NOT_REPORTED,
) -> MeasuredValue:
    """Fill missing value/unit/basis from Methods without overwriting reported table values."""
    new_val, new_unit, new_basis = target.value, target.unit, target.basis
    changed = False
    if target.value == NOT_REPORTED and default.value != NOT_REPORTED:
        new_val = default.value
        new_unit = default.unit if target.unit == NOT_REPORTED else target.unit
        new_basis = default.basis if target.basis == NOT_REPORTED else target.basis
        changed = True
    elif target.value != NOT_REPORTED:
        if target.unit == NOT_REPORTED and default.unit != NOT_REPORTED:
            new_unit = default.unit
            changed = True
        if target.basis == NOT_REPORTED:
            if default.basis != NOT_REPORTED:
                new_basis = default.basis
                changed = True
            elif fallback_basis != NOT_REPORTED:
                new_basis = fallback_basis
                changed = True
    if changed:
        linked_fields.append(field_path)
    return MeasuredValue(value=new_val, unit=new_unit, basis=new_basis)


def _fill_str(
    current: str,
    default: str,
    field_path: str,
    linked_fields: list[str],
) -> str:
    if current == NOT_REPORTED and default != NOT_REPORTED:
        linked_fields.append(field_path)
        return default
    return current


def link_methods_to_record(
    record: ExperimentRecord,
    methods: PaperMethodsContext,
) -> ExperimentRecord:
    """Stage 2: link shared Methods defaults ONLY into ``"Not Reported"`` fields."""
    if not methods.applies_to_all_runs:
        note = f"Stage 2 Methods-Linking skipped: {methods.scope_note}"
        if note not in record.provenance.validation_flags:
            record.provenance.validation_flags.append(note)
        return record

    linked = list(record.provenance.methods_linked_fields)

    # Group 1: Biomass
    b = record.biomass
    mb = methods.biomass
    record.biomass = BiomassInfo(
        raw_feedstock=_fill_str(b.raw_feedstock, mb.raw_feedstock, "biomass.raw_feedstock", linked),
        composition=_fill_str(b.composition, mb.composition, "biomass.composition", linked),
        lignin_content=_merge_measured(b.lignin_content, mb.lignin_content, "biomass.lignin_content", linked),
        particle_size=_merge_measured(b.particle_size, mb.particle_size, "biomass.particle_size", linked),
    )

    # Group 2: Pretreatment
    p = record.pretreatment
    mp = methods.pretreatment
    record.pretreatment = PretreatmentInfo(
        method=_fill_str(p.method, mp.method, "pretreatment.method", linked),
        solvent_or_chemical=_fill_str(p.solvent_or_chemical, mp.solvent_or_chemical, "pretreatment.solvent_or_chemical", linked),
        temperature=_merge_measured(p.temperature, mp.temperature, "pretreatment.temperature", linked),
        duration=_merge_measured(p.duration, mp.duration, "pretreatment.duration", linked),
        other_parameters=_fill_str(p.other_parameters, mp.other_parameters, "pretreatment.other_parameters", linked),
    )

    # Group 3: Catalyst (never overwrite run-specific catalyst_name/type/support/metal_loading!)
    c = record.catalyst
    mc = methods.catalyst
    # Only inherit catalyst composition/support from Methods if this run did NOT report its own catalyst
    if c.catalyst_name == NOT_REPORTED and c.catalyst_type_and_active_metal == NOT_REPORTED:
        new_cat_name = _fill_str(c.catalyst_name, mc.catalyst_name, "catalyst.catalyst_name", linked)
        new_cat_type = _fill_str(c.catalyst_type_and_active_metal, mc.catalyst_type_and_active_metal, "catalyst.catalyst_type_and_active_metal", linked)
        new_support = _fill_str(c.support, mc.support, "catalyst.support", linked)
        new_loading = _merge_measured(c.metal_loading, mc.metal_loading, "catalyst.metal_loading", linked)
    else:
        new_cat_name = c.catalyst_name
        new_cat_type = c.catalyst_type_and_active_metal
        new_support = c.support
        new_loading = c.metal_loading
    record.catalyst = CatalystInfo(
        catalyst_name=new_cat_name,
        catalyst_type_and_active_metal=new_cat_type,
        support=new_support,
        metal_loading=new_loading,
        catalyst_to_biomass_ratio=_merge_measured(
            c.catalyst_to_biomass_ratio,
            mc.catalyst_to_biomass_ratio,
            "catalyst.catalyst_to_biomass_ratio",
            linked,
        ),
        preparation_method=_fill_str(c.preparation_method, mc.preparation_method, "catalyst.preparation_method", linked),
    )

    # Group 4: Reaction Conditions
    rc = record.reaction_conditions
    mrc = methods.reaction_conditions
    record.reaction_conditions = ReactionConditions(
        temperature=_merge_measured(rc.temperature, mrc.temperature, "reaction_conditions.temperature", linked),
        h2_pressure_or_atmosphere=_merge_measured(
            rc.h2_pressure_or_atmosphere,
            mrc.h2_pressure_or_atmosphere,
            "reaction_conditions.h2_pressure_or_atmosphere",
            linked,
        ),
        solvent_composition=_fill_str(rc.solvent_composition, mrc.solvent_composition, "reaction_conditions.solvent_composition", linked),
        reaction_duration=_merge_measured(rc.reaction_duration, mrc.reaction_duration, "reaction_conditions.reaction_duration", linked),
        catalyst_loading=_merge_measured(rc.catalyst_loading, mrc.catalyst_loading, "reaction_conditions.catalyst_loading", linked),
        biomass_loading=_merge_measured(rc.biomass_loading, mrc.biomass_loading, "reaction_conditions.biomass_loading", linked),
        reactor_type_and_configuration=_fill_str(
            rc.reactor_type_and_configuration,
            mrc.reactor_type_and_configuration,
            "reaction_conditions.reactor_type_and_configuration",
            linked,
        ),
    )

    # Group 5: Outcome calculation basis backfill ONLY when basis missing and default explicitly applies
    out = record.outcomes
    if methods.default_yield_basis != NOT_REPORTED:
        out.lignin_oil_yield = _merge_measured(
            out.lignin_oil_yield, MeasuredValue(), "outcomes.lignin_oil_yield.basis", linked,
            fallback_basis=methods.default_yield_basis,
        )
        out.monomer_yield = _merge_measured(
            out.monomer_yield, MeasuredValue(), "outcomes.monomer_yield.basis", linked,
            fallback_basis=methods.default_yield_basis,
        )
    if methods.default_selectivity_basis != NOT_REPORTED:
        out.product_selectivity = _merge_measured(
            out.product_selectivity, MeasuredValue(), "outcomes.product_selectivity.basis", linked,
            fallback_basis=methods.default_selectivity_basis,
        )
    record.outcomes = out
    record.provenance.methods_linked_fields = list(dict.fromkeys(linked))
    return record


_RECORD_JSON_TEMPLATE = """{
  "records": [
    {
      "run_label": "R1",
      "source_row_index": 0,
      "biomass": {
        "raw_feedstock": "Not Reported",
        "composition": "Not Reported",
        "lignin_content": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
        "particle_size": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"}
      },
      "pretreatment": {
        "method": "Not Reported",
        "solvent_or_chemical": "Not Reported",
        "temperature": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
        "duration": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
        "other_parameters": "Not Reported"
      },
      "catalyst": {
        "catalyst_name": "Ru/C",
        "catalyst_type_and_active_metal": "Supported metal / Ru",
        "support": "C",
        "metal_loading": {"value": "5.0", "unit": "wt%", "basis": "Not Reported"},
        "catalyst_to_biomass_ratio": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
        "preparation_method": "Not Reported"
      },
      "reaction_conditions": {
        "temperature": {"value": "250", "unit": "°C", "basis": "Not Reported"},
        "h2_pressure_or_atmosphere": {"value": "4.0", "unit": "MPa H2", "basis": "Not Reported"},
        "solvent_composition": "methanol",
        "reaction_duration": {"value": "3", "unit": "h", "basis": "Not Reported"},
        "catalyst_loading": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
        "biomass_loading": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
        "reactor_type_and_configuration": "100 mL batch autoclave"
      },
      "outcomes": {
        "lignin_oil_yield": {"value": "68.5", "unit": "wt%", "basis": "wt% on Klason lignin"},
        "monomer_yield": {"value": "44.2", "unit": "wt%", "basis": "wt% on Klason lignin"},
        "product_selectivity": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
        "delignification_pct": {"value": "82.0", "unit": "%", "basis": "Not Reported"},
        "lignin_conversion": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
        "individual_product_distribution": "Propylsyringol (major product)",
        "other_reported_metrics": "Not Reported"
      },
      "page_number": 2,
      "table_or_figure_ref": "Table 1",
      "supporting_text": "Exact verbatim row/caption excerpt copied from source."
    }
  ],
  "notes": []
}"""


def _build_table_prompt(doc: PreprocessedDocument, table: LinkedTable) -> tuple[str, str]:
    footnotes_str = "\n".join(f"- {fn}" for fn in table.footnotes) if table.footnotes else "None"
    snippets_str = (
        "\n".join(f"- {sn}" for sn in table.referencing_snippets[:4])
        if table.referencing_snippets
        else "None"
    )
    source_blob = "\n".join(
        [
            table.label,
            table.caption,
            table.markdown,
            *table.footnotes,
            *table.referencing_snippets[:4],
        ]
    )
    prompt = (
        f"Paper ID: {doc.paper_id}\n"
        f"DOI: {doc.doi}\n"
        f"Title: {doc.title}\n"
        f"Table ID: {table.table_id}\n"
        f"Table Label: {table.label}\n"
        f"Page Number: {table.page_number}\n"
        f"Expected Data Rows: {table.num_rows} (extract each experimental run row separately; never merge rows)\n\n"
        f"Table Caption:\n{table.caption}\n\n"
        f"Table Markdown:\n{table.markdown}\n\n"
        f"Table Footnotes:\n{footnotes_str}\n\n"
        f"Nearby Results Prose Referencing {table.label}:\n{snippets_str}\n\n"
        "Return ONLY a JSON object matching this schema structure (replace example values strictly with values from this table/caption/footnotes/snippets, or 'Not Reported'):\n"
        f"{_RECORD_JSON_TEMPLATE}"
    )
    return prompt, source_blob


def _build_prose_fallback_prompt(doc: PreprocessedDocument) -> tuple[str, str]:
    results_chunks = [
        c for c in doc.chunks if c.canonical_section in {"Results & Discussion", "Abstract"}
    ]
    blob = "\n\n".join(
        f"[Page {c.page_start} | {c.canonical_section}]\n{c.text}"
        for c in results_chunks[:8]
    )
    prompt = (
        f"Paper ID: {doc.paper_id}\n"
        f"DOI: {doc.doi}\n"
        f"Title: {doc.title}\n\n"
        "No experimental data table was detected. Extract each distinct RCF / lignin "
        "depolymerization experimental run reported in the Results/Abstract prose below "
        "as a separate object in `records` (set source_row_index=null and include page_number "
        "and table_or_figure_ref like 'Results & Discussion p.X'). Use 'Not Reported' for missing fields.\n\n"
        f"Source Text:\n{blob}\n\n"
        "Return ONLY a JSON object matching this structure:\n"
        f"{_RECORD_JSON_TEMPLATE}"
    )
    return prompt, blob


_METHODS_JSON_TEMPLATE = """{
  "biomass": {
    "raw_feedstock": "Not Reported",
    "composition": "Not Reported",
    "lignin_content": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "particle_size": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"}
  },
  "pretreatment": {
    "method": "Not Reported",
    "solvent_or_chemical": "Not Reported",
    "temperature": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "duration": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "other_parameters": "Not Reported"
  },
  "catalyst": {
    "catalyst_name": "Not Reported",
    "catalyst_type_and_active_metal": "Not Reported",
    "support": "Not Reported",
    "metal_loading": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "catalyst_to_biomass_ratio": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "preparation_method": "Not Reported"
  },
  "reaction_conditions": {
    "temperature": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "h2_pressure_or_atmosphere": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "solvent_composition": "Not Reported",
    "reaction_duration": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "catalyst_loading": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "biomass_loading": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
    "reactor_type_and_configuration": "Not Reported"
  },
  "default_yield_basis": "Not Reported",
  "default_selectivity_basis": "Not Reported",
  "applies_to_all_runs": true,
  "scope_note": "Brief explanation of which runs these shared conditions apply to.",
  "methods_page_number": 1,
  "methods_supporting_text": "Exact verbatim excerpt covering the shared conditions."
}"""


def _build_methods_prompt(doc: PreprocessedDocument) -> tuple[str, str, int]:
    methods_chunks = [c for c in doc.chunks if c.canonical_section == "Experimental Methods"]
    abstract_chunks = [c for c in doc.chunks if c.canonical_section == "Abstract"]
    if not methods_chunks and not abstract_chunks:
        return "", "", 1

    parts: list[str] = []
    if abstract_chunks:
        parts.append("[Abstract]\n" + "\n\n".join(c.text for c in abstract_chunks[:2]))
    if methods_chunks:
        parts.append(
            "[Experimental / Materials & Methods]\n"
            + "\n\n".join(f"(Page {c.page_start})\n{c.text}" for c in methods_chunks[:8])
        )
    blob = "\n\n".join(parts)
    methods_page = methods_chunks[0].page_start if methods_chunks else abstract_chunks[0].page_start

    prompt = (
        f"Paper ID: {doc.paper_id}\n"
        f"Title: {doc.title}\n\n"
        f"Source Methods Text:\n{blob[:10000]}\n\n"
        "Return ONLY a JSON object with EXACTLY these keys (no extra keys; replace values strictly from the text above or 'Not Reported'):\n"
        f"{_METHODS_JSON_TEMPLATE}"
    )
    return prompt, blob, methods_page


class ExperimentalExtractor:
    """Two-stage Table-First + Methods-Linking extractor backed by ``FreeTierLLMClient``."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_client: FreeTierLLMClient | None = None,
        max_tokens: int = 8192,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_tokens = max_tokens
        if llm_client is not None:
            self.llm = llm_client
            self._owns_llm = False
        else:
            providers = build_extraction_providers(self.settings)
            self.llm = FreeTierLLMClient(settings=self.settings, providers=providers)
            self._owns_llm = True

    def extract_paper(
        self,
        parsed_doc: ParsedDocument,
    ) -> tuple[list[ExperimentRecord], ExtractionFileSummary]:
        """Run Stage 1 (Table-First) + Stage 2 (Methods-Linking) + Validation on 1 paper."""
        pre_doc = preprocess_and_chunk_document(parsed_doc)
        paper_id = pre_doc.paper_id
        doi = pre_doc.doi

        providers_used: list[str] = []
        cache_hits = 0
        warnings: list[str] = list(pre_doc.warnings)

        # ---- Stage 1: Table-First Extraction ----
        exp_tables = [t for t in pre_doc.linked_tables if _looks_like_experimental_table(t)]
        stage1_records: list[tuple[ExperimentRecord, str]] = []
        tables_processed = 0
        prose_fallback_used = False

        for table in exp_tables:
            tables_processed += 1
            prompt, source_blob = _build_table_prompt(pre_doc, table)
            draft, llm_resp = self.llm.generate_structured(
                prompt=prompt,
                schema=_DraftRunsResponse,
                system_prompt=_STAGE1_SYSTEM_PROMPT,
                max_tokens=self.max_tokens,
                prompt_version="exp_extract_stage1_table_v1",
            )
            providers_used.append(f"{llm_resp.provider}:{llm_resp.model}")
            if llm_resp.cached:
                cache_hits += 1

            tbl_tag = re.sub(r"[^a-z0-9]+", "_", table.label.lower()).strip("_") or table.table_id.split("_")[-1]
            for idx, run in enumerate(draft.records):
                row_idx = run.source_row_index if run.source_row_index is not None else idx
                rec_id = f"{paper_id}_{tbl_tag}_r{row_idx:02d}"
                rec = ExperimentRecord(
                    record_id=rec_id,
                    run_label=run.run_label,
                    biomass=run.biomass,
                    pretreatment=run.pretreatment,
                    catalyst=run.catalyst,
                    reaction_conditions=run.reaction_conditions,
                    outcomes=run.outcomes,
                    provenance=ExperimentProvenance(
                        paper_id=paper_id,
                        doi=doi,
                        page_number=table.page_number,
                        table_or_figure_ref=table.label if table.label != NOT_REPORTED else table.table_id,
                        supporting_text=run.supporting_text,
                        extraction_stage="table_row",
                        source_table_id=table.table_id,
                        source_row_index=row_idx,
                    ),
                )
                stage1_records.append((rec, source_blob))

        # Prose-only fallback when no experimental table yields records
        if not stage1_records:
            prose_fallback_used = True
            p_prompt, p_blob = _build_prose_fallback_prompt(pre_doc)
            if p_blob.strip():
                draft, llm_resp = self.llm.generate_structured(
                    prompt=p_prompt,
                    schema=_DraftRunsResponse,
                    system_prompt=_STAGE1_SYSTEM_PROMPT,
                    max_tokens=self.max_tokens,
                    prompt_version="exp_extract_stage1_prose_v1",
                )
                providers_used.append(f"{llm_resp.provider}:{llm_resp.model}")
                if llm_resp.cached:
                    cache_hits += 1
                for idx, run in enumerate(draft.records):
                    page_no = max(1, int(run.page_number or 1))
                    rec = ExperimentRecord(
                        record_id=f"{paper_id}_prose_r{idx:02d}",
                        run_label=run.run_label,
                        biomass=run.biomass,
                        pretreatment=run.pretreatment,
                        catalyst=run.catalyst,
                        reaction_conditions=run.reaction_conditions,
                        outcomes=run.outcomes,
                        provenance=ExperimentProvenance(
                            paper_id=paper_id,
                            doi=doi,
                            page_number=page_no,
                            table_or_figure_ref=(
                                run.table_or_figure_ref
                                if run.table_or_figure_ref != NOT_REPORTED
                                else f"Results prose (p.{page_no})"
                            ),
                            supporting_text=run.supporting_text,
                            extraction_stage="results_prose",
                            source_table_id=None,
                            source_row_index=None,
                        ),
                    )
                    stage1_records.append((rec, p_blob))
            else:
                warnings.append("No experimental tables or Results/Abstract prose found for extraction.")

        # ---- Stage 2: Methods-Linking Enrichment ----
        m_prompt, methods_blob, methods_page = _build_methods_prompt(pre_doc)
        methods_ctx = PaperMethodsContext(methods_page_number=methods_page)
        if m_prompt:
            methods_ctx, m_resp = self.llm.generate_structured(
                prompt=m_prompt,
                schema=PaperMethodsContext,
                system_prompt=_STAGE2_SYSTEM_PROMPT,
                max_tokens=self.max_tokens,
                prompt_version="exp_extract_stage2_methods_v2",
            )
            providers_used.append(f"{m_resp.provider}:{m_resp.model}")
            if m_resp.cached:
                cache_hits += 1
            if methods_ctx.methods_page_number < 1:
                methods_ctx.methods_page_number = methods_page
        else:
            warnings.append("No Experimental Methods or Abstract text available for Stage 2 linking.")

        # ---- Link, Validate & Deduplicate (never merging distinct runs!) ----
        final_by_key: dict[tuple[str, str | None, int | None, str], ExperimentRecord] = {}
        ordered_keys: list[tuple[str, str | None, int | None, str]] = []
        total_linked = 0
        total_flags = 0

        for rec, source_blob in stage1_records:
            linked_rec = link_methods_to_record(rec, methods_ctx)
            validated = validate_experiment_record(linked_rec, source_blob, methods_blob)
            stage_key = (
                validated.provenance.paper_id,
                validated.provenance.source_table_id,
                validated.provenance.source_row_index,
                validated.record_id if validated.provenance.source_row_index is None else "",
            )
            if stage_key in final_by_key:
                # Duplicate extraction of identical row -> keep the more populated record
                prev = final_by_key[stage_key]
                prev_score = sum(
                    1 for mv in (
                        prev.outcomes.lignin_oil_yield,
                        prev.outcomes.monomer_yield,
                        prev.outcomes.delignification_pct,
                        prev.reaction_conditions.temperature,
                    ) if mv.is_reported
                )
                curr_score = sum(
                    1 for mv in (
                        validated.outcomes.lignin_oil_yield,
                        validated.outcomes.monomer_yield,
                        validated.outcomes.delignification_pct,
                        validated.reaction_conditions.temperature,
                    ) if mv.is_reported
                )
                if curr_score > prev_score:
                    final_by_key[stage_key] = validated
            else:
                final_by_key[stage_key] = validated
                ordered_keys.append(stage_key)

        final_records = [final_by_key[k] for k in ordered_keys]
        for rec in final_records:
            total_linked += len(rec.provenance.methods_linked_fields)
            total_flags += len(rec.provenance.validation_flags)

        summary = ExtractionFileSummary(
            paper_id=paper_id,
            doi=doi,
            tables_processed=tables_processed,
            prose_fallback_used=prose_fallback_used,
            records_extracted=len(final_records),
            methods_fields_linked_count=total_linked,
            validation_flag_count=total_flags,
            llm_providers_used=list(dict.fromkeys(providers_used)),
            llm_cache_hits=cache_hits,
            warnings=warnings,
        )
        return final_records, summary

    def close(self) -> None:
        if self._owns_llm:
            self.llm.close()

    def __enter__(self) -> "ExperimentalExtractor":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
