"""Lightweight smoke tests for Module 8 Streamlit app helpers and imports.

Verifies data loaders, filtering, basis-safe chart prep, upload filename
sanitization, and Streamlit module importability cleanly even when optional
runtime data files (datasets, eval reports, parsed papers) are absent.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd

from app.streamlit_app import (
    DEFAULT_PRESET_QUESTIONS,
    build_basis_grouped_yield_df,
    filter_dataset_with_search,
    load_dataset_safe,
    load_evaluation_safe,
    load_paper_library_safe,
    load_preset_questions_safe,
    sanitize_upload_filename,
)


def test_streamlit_module_imports_cleanly() -> None:
    mod = importlib.import_module("app.streamlit_app")
    assert hasattr(mod, "main")
    assert len(DEFAULT_PRESET_QUESTIONS) == 10


def test_safe_loaders_handle_missing_files(tmp_path: Path) -> None:
    df, src = load_dataset_safe(tmp_path / "no_datasets")
    assert df.empty and src == ""

    ev = load_evaluation_safe(tmp_path / "no_eval")
    assert ev["available"] is False
    assert ev["summary_df"].empty
    assert ev["report"] is None
    assert ev["report_md"] == ""

    lib = load_paper_library_safe(tmp_path / "no_parsed", pd.DataFrame())
    assert lib.empty

    presets = load_preset_questions_safe(tmp_path / "no_gt.json")
    assert len(presets) == 10


def test_dataset_filtering_basis_safe_chart_and_filename_sanitize() -> None:
    df = pd.DataFrame(
        [
            {
                "paper_id": "p1",
                "run_label": "R1",
                "feedstock": "birch sawdust",
                "pretreatment": "Not Reported",
                "catalyst": "Ru/C",
                "catalyst_support": "C",
                "reactor": "batch autoclave",
                "monomer_yield": "44.2 wt%",
                "monomer_yield_basis": "wt% on Klason lignin",
            },
            {
                "paper_id": "p2",
                "run_label": "R1",
                "feedstock": "pine sawdust",
                "pretreatment": "dilute acid",
                "catalyst": "Pd/C",
                "catalyst_support": "C",
                "reactor": "flow-through",
                "monomer_yield": "18.5 wt%",
                "monomer_yield_basis": "wt% on dry biomass",
            },
        ]
    )

    f1 = filter_dataset_with_search(df, catalysts=["Ru/C"], search_text="autoclave")
    assert len(f1) == 1 and f1.loc[0, "paper_id"] == "p1"

    # Chart must strictly isolate rows with matching calculation basis
    kl_only = build_basis_grouped_yield_df(
        df,
        yield_col="monomer_yield",
        basis_col="monomer_yield_basis",
        selected_basis="wt% on Klason lignin",
    )
    assert len(kl_only) == 1
    assert float(kl_only.loc[0, "yield_numeric"]) == 44.2

    assert sanitize_upload_filename("My Paper (2024) Final!.PDF") == "My_Paper_2024_Final.pdf"
    assert sanitize_upload_filename("../../etc/evil.pdf") == "evil.pdf"
