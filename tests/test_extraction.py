"""Unit and integration tests for Module 6: structured experimental extraction,
Methods-Linking, unit/basis validation, non-merging, and Pandas dataset management.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import SecretStr

from src.config import Settings
from src.extraction.dataset_manager import (
    REQUIRED_COLUMNS,
    filter_experiments,
    load_experiments_dataframe,
    load_experiments_json,
    save_dataset,
)
from src.extraction.experiment_extractor import (
    ExperimentalExtractor,
    link_methods_to_record,
    validate_experiment_record,
)
from src.ingestion.pdf_parser import ScientificPDFParser
from src.llm.client import (
    EXTRACTION_GEMINI_FALLBACK,
    EXTRACTION_GEMINI_PRIMARY,
    EXTRACTION_OPENROUTER_FALLBACK,
    FreeTierLLMClient,
    ProviderConfig,
    build_extraction_providers,
    is_gemini_helium_model,
)
from src.schemas.document import NOT_REPORTED
from src.schemas.experiment import (
    BiomassInfo,
    CatalystInfo,
    ExperimentalOutcomes,
    ExperimentProvenance,
    ExperimentRecord,
    MeasuredValue,
    PaperMethodsContext,
    ReactionConditions,
)

FIXTURE_PDF = Path(__file__).resolve().parent / "fixtures" / "synthetic_rcf_paper.pdf"


class _CapturingFakeSDK:
    """Mock SDK that records exact request kwargs to verify omitted Gemini Helium params."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.recorded_kwargs: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.recorded_kwargs.append(kwargs)
        payload = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=payload), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=120, total_tokens=220),
        )


def test_not_reported_defaults_and_measured_value_normalization() -> None:
    rec = ExperimentRecord(
        record_id="p1_tbl1_r00",
        provenance=ExperimentProvenance(
            paper_id="p1",
            page_number=2,
            supporting_text="R1 | Ru/C | 44.2",
        ),
    )
    assert rec.run_label == NOT_REPORTED
    assert rec.biomass.raw_feedstock == NOT_REPORTED
    assert rec.biomass.lignin_content.value == NOT_REPORTED
    assert rec.catalyst.catalyst_name == NOT_REPORTED
    assert rec.reaction_conditions.temperature.value == NOT_REPORTED
    assert rec.outcomes.monomer_yield.basis == NOT_REPORTED

    # Blank / N/A / dash normalize strictly to "Not Reported"
    mv_blank = MeasuredValue(value="n.r.", unit="-", basis="N/A")
    assert mv_blank.value == NOT_REPORTED
    assert mv_blank.unit == NOT_REPORTED
    assert mv_blank.basis == NOT_REPORTED

    # Exact unit formatting without duplication
    assert MeasuredValue(value="44.2", unit="wt%").format_value_unit() == "44.2 wt%"
    assert MeasuredValue(value="44.2 wt%", unit="wt%").format_value_unit() == "44.2 wt%"


def test_gemini_helium_omits_sampling_params_and_fallback_chain() -> None:
    assert is_gemini_helium_model("gemini-helium") is True
    assert is_gemini_helium_model("gemini-4-hydrogen") is False

    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("gem-key"),
        openrouter_api_key=SecretStr("or-key"),
    )
    chain = build_extraction_providers(settings)
    assert [p.model for p in chain] == [
        EXTRACTION_GEMINI_PRIMARY,
        EXTRACTION_GEMINI_FALLBACK,
        EXTRACTION_OPENROUTER_FALLBACK,
    ]

    fake = _CapturingFakeSDK(['{"ok": true}'])
    provider = ProviderConfig(
        name="gemini",
        api_key=SecretStr("gem-key"),
        model="gemini-helium",
        base_url="https://example.invalid/gemini",
    )
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        with FreeTierLLMClient(
            settings=Settings(_env_file=None, llm_cache_path=Path(td) / "c.sqlite"),
            providers=[provider],
            client_factory=lambda _p, _t: fake,
        ) as client:
            client.generate(
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.7,
                top_p=0.9,
                top_k=40,
            )
    sent = fake.recorded_kwargs[0]
    assert "temperature" not in sent
    assert "top_p" not in sent
    assert "top_k" not in sent
    assert "extra_body" not in sent


def test_methods_linking_never_overwrites_table_values_and_validates_units() -> None:
    rec = ExperimentRecord(
        record_id="p1_t1_r00",
        run_label="R1",
        catalyst=CatalystInfo(
            catalyst_name="Pd/C",
            catalyst_type_and_active_metal="Supported metal / Pd",
            support="C",
            metal_loading=MeasuredValue(value="5.0", unit="wt%"),
        ),
        reaction_conditions=ReactionConditions(
            temperature=MeasuredValue(value="220", unit="°C"),  # run-specific override!
        ),
        outcomes=ExperimentalOutcomes(
            monomer_yield=MeasuredValue(value="39.8", unit="wt%"),  # missing basis
            delignification_pct=MeasuredValue(value="95.0", unit="MPa"),  # bad unit + ungrounded number
        ),
        provenance=ExperimentProvenance(
            paper_id="p1",
            doi="10.1039/TEST",
            page_number=2,
            table_or_figure_ref="Table 1",
            supporting_text="R1 | Pd/C | 5.0 | 220 °C | 39.8",
        ),
    )
    methods = PaperMethodsContext(
        biomass=BiomassInfo(
            raw_feedstock="debarked birch sawdust",
            lignin_content=MeasuredValue(value="20.4", unit="wt%", basis="dry biomass basis"),
        ),
        catalyst=CatalystInfo(
            catalyst_name="Ru/C",  # must NOT overwrite Pd/C!
            catalyst_to_biomass_ratio=MeasuredValue(value="0.10", unit="g/g"),
        ),
        reaction_conditions=ReactionConditions(
            temperature=MeasuredValue(value="250", unit="°C"),  # must NOT overwrite 220 °C!
            h2_pressure_or_atmosphere=MeasuredValue(value="4.0", unit="MPa H2"),
            solvent_composition="methanol",
            reaction_duration=MeasuredValue(value="3", unit="h"),
            reactor_type_and_configuration="100 mL Parr batch autoclave",
        ),
        default_yield_basis="wt% on Klason lignin",
        applies_to_all_runs=True,
        methods_supporting_text="2.0 g birch sawdust, 40 mL methanol, 4.0 MPa H2, 3 h, 250 °C.",
    )

    linked = link_methods_to_record(rec, methods)
    # Run-specific values preserved
    assert linked.catalyst.catalyst_name == "Pd/C"
    assert linked.reaction_conditions.temperature.value == "220"
    # Missing fields cleanly linked from Methods
    assert linked.biomass.raw_feedstock == "debarked birch sawdust"
    assert linked.reaction_conditions.solvent_composition == "methanol"
    assert linked.reaction_conditions.h2_pressure_or_atmosphere.unit == "MPa H2"
    assert linked.outcomes.monomer_yield.basis == "wt% on Klason lignin"
    assert "biomass.raw_feedstock" in linked.provenance.methods_linked_fields
    assert "outcomes.monomer_yield.basis" in linked.provenance.methods_linked_fields

    # Validation catches bad unit + ungrounded numeric token
    validated = validate_experiment_record(
        linked,
        source_blob="R1 | Pd/C | 5.0 | 220 °C | 39.8",
        methods_blob=methods.methods_supporting_text,
    )
    flags = " ".join(validated.provenance.validation_flags)
    assert "Unexpected unit" in flags
    assert "Ungrounded numeric token" in flags


def test_two_stage_extraction_non_merging_and_dataset_export(tmp_path: Path) -> None:
    parsed = ScientificPDFParser().parse(FIXTURE_PDF, backend="pymupdf")

    stage1_json = json.dumps(
        {
            "records": [
                {
                    "run_label": "R1",
                    "source_row_index": 0,
                    "catalyst": {
                        "catalyst_name": "Ru/C",
                        "catalyst_type_and_active_metal": "Supported metal / Ru",
                        "support": "C",
                        "metal_loading": {"value": "5.0", "unit": "wt%", "basis": "Not Reported"},
                    },
                    "outcomes": {
                        "lignin_oil_yield": {"value": "68.5", "unit": "wt%", "basis": "wt% on Klason lignin"},
                        "monomer_yield": {"value": "44.2", "unit": "wt%", "basis": "wt% on Klason lignin"},
                        "delignification_pct": {"value": "82.0", "unit": "%", "basis": "Not Reported"},
                        "individual_product_distribution": "Propylsyringol",
                    },
                    "page_number": 2,
                    "table_or_figure_ref": "Table 1",
                    "supporting_text": "R1 | Ru/C | 5.0 | 68.5 | 44.2 | 82.0 | Propylsyringol",
                },
                {
                    "run_label": "R2",
                    "source_row_index": 1,
                    "catalyst": {
                        "catalyst_name": "Pd/C",
                        "catalyst_type_and_active_metal": "Supported metal / Pd",
                        "support": "C",
                        "metal_loading": {"value": "5.0", "unit": "wt%", "basis": "Not Reported"},
                    },
                    "outcomes": {
                        "lignin_oil_yield": {"value": "64.1", "unit": "wt%", "basis": "wt% on Klason lignin"},
                        "monomer_yield": {"value": "39.8", "unit": "wt%", "basis": "wt% on Klason lignin"},
                        "delignification_pct": {"value": "78.5", "unit": "%", "basis": "Not Reported"},
                        "individual_product_distribution": "Propanol-syringol",
                    },
                    "page_number": 2,
                    "table_or_figure_ref": "Table 1",
                    "supporting_text": "R2 | Pd/C | 5.0 | 64.1 | 39.8 | 78.5 | Propanol-syringol",
                },
                {
                    "run_label": "R3",
                    "source_row_index": 2,
                    "catalyst": {
                        "catalyst_name": "Ni/Al2O3",
                        "catalyst_type_and_active_metal": "Supported metal / Ni",
                        "support": "Al2O3",
                        "metal_loading": {"value": "10.0", "unit": "wt%", "basis": "Not Reported"},
                    },
                    "outcomes": {
                        "lignin_oil_yield": {"value": "51.0", "unit": "wt%", "basis": "wt% on Klason lignin"},
                        "monomer_yield": {"value": "28.4", "unit": "wt%", "basis": "wt% on Klason lignin"},
                        "delignification_pct": {"value": "Not Reported", "unit": "Not Reported", "basis": "Not Reported"},
                        "individual_product_distribution": "Propylguaiacol",
                    },
                    "page_number": 2,
                    "table_or_figure_ref": "Table 1",
                    "supporting_text": "R3 | Ni/Al2O3 | 10.0 | 51.0 | 28.4 | Not Reported | Propylguaiacol",
                },
            ],
            "notes": [],
        }
    )
    stage2_json = json.dumps(
        {
            "biomass": {
                "raw_feedstock": "debarked birch sawdust",
                "composition": "20.4 wt% Klason lignin, 41.2 wt% glucan, 21.8 wt% xylan",
                "lignin_content": {"value": "20.4", "unit": "wt%", "basis": "dry biomass basis"},
                "particle_size": {"value": "0.25-0.50", "unit": "mm", "basis": "Not Reported"},
            },
            "catalyst": {
                "catalyst_to_biomass_ratio": {"value": "0.10", "unit": "g/g", "basis": "Not Reported"}
            },
            "reaction_conditions": {
                "temperature": {"value": "250", "unit": "°C", "basis": "Not Reported"},
                "h2_pressure_or_atmosphere": {"value": "4.0", "unit": "MPa H2", "basis": "cold pressure"},
                "solvent_composition": "methanol",
                "reaction_duration": {"value": "3", "unit": "h", "basis": "Not Reported"},
                "catalyst_loading": {"value": "0.20", "unit": "g", "basis": "Not Reported"},
                "biomass_loading": {"value": "2.0", "unit": "g", "basis": "dry basis"},
                "reactor_type_and_configuration": "100 mL stainless-steel Parr batch autoclave",
            },
            "default_yield_basis": "wt% on Klason lignin",
            "applies_to_all_runs": True,
            "scope_note": "Shared batch autoclave setup for R1-R3.",
            "methods_page_number": 1,
            "methods_supporting_text": "100 mL stainless-steel Parr batch autoclave loaded with 2.0 g dry birch sawdust, 0.20 g catalyst, and 40 mL methanol.",
        }
    )

    fake_sdk = _CapturingFakeSDK([stage1_json, stage2_json])
    provider = ProviderConfig(
        name="gemini",
        api_key=SecretStr("g-key"),
        model="gemini-helium",
        base_url="https://example.invalid/gemini",
    )
    settings = Settings(_env_file=None, llm_cache_path=tmp_path / "llm_cache.sqlite")
    with (
        FreeTierLLMClient(
            settings=settings,
            providers=[provider],
            client_factory=lambda _p, _t: fake_sdk,
        ) as llm,
        ExperimentalExtractor(settings=settings, llm_client=llm) as extractor,
    ):
        records, fsum = extractor.extract_paper(parsed)

    # Non-merging: strictly 3 separate rows for R1, R2, R3
    assert len(records) == 3
    assert [r.run_label for r in records] == ["R1", "R2", "R3"]
    assert fsum.tables_processed == 1
    assert fsum.prose_fallback_used is False
    assert fsum.methods_fields_linked_count > 0
    assert records[2].outcomes.delignification_pct.value == NOT_REPORTED
    assert records[0].reaction_conditions.temperature.value == "250"

    # Gemini Helium omitted sampling params in both calls
    for kw in fake_sdk.recorded_kwargs:
        assert "temperature" not in kw
        assert "top_p" not in kw
        assert "top_k" not in kw

    # Export JSON, CSV, Parquet & verify all required columns + round-trip
    json_path, csv_path, parquet_path = save_dataset(records, tmp_path / "datasets")
    assert json_path.exists() and csv_path.exists() and parquet_path.exists()
    assert len(load_experiments_json(json_path)) == 3

    df_parquet = load_experiments_dataframe(parquet_path)
    df_csv = load_experiments_dataframe(csv_path)
    for col in REQUIRED_COLUMNS:
        assert col in df_parquet.columns
        assert col in df_csv.columns
    assert len(df_parquet) == 3
    assert df_parquet.loc[2, "delignification"] == NOT_REPORTED
    assert df_parquet.loc[0, "monomer_yield_basis"] == "wt% on Klason lignin"

    # Filtering utilities
    only_ni = filter_experiments(df_parquet, catalyst="Ni/Al2O3", catalyst_support="Al2O3")
    assert len(only_ni) == 1 and only_ni.loc[0, "run_label"] == "R3"
    only_birch_250 = filter_experiments(
        df_parquet, feedstock="birch", reactor="autoclave", temp_min=240, temp_max=260
    )
    assert len(only_birch_250) == 3
    none_high = filter_experiments(df_parquet, temp_min=300)
    assert none_high.empty
