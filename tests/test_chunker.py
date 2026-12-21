"""Verification tests for Module 2: scientific preprocessing, section classification,
table/figure/caption/footnote linking, and provenance-tracked chunking.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.ingestion.pdf_parser import ScientificPDFParser
from src.preprocessing.chunker import (
    classify_canonical_section,
    clean_scientific_text,
    extract_table_and_figure_refs,
    main as run_chunker_main,
    preprocess_and_chunk_document,
    split_scientific_sentences,
)
from src.schemas.chunk import ChunkingConfig, PreprocessedDocument, TrackedChunk
from src.schemas.document import (
    NOT_REPORTED,
    ExtractedTable,
    PaperMetadata,
    ParsedDocument,
    ParseQualityMetrics,
    TextBlock,
)

FIXTURE_PDF = Path(__file__).resolve().parent / "fixtures" / "synthetic_rcf_paper.pdf"


def test_clean_scientific_text_preserves_chemistry() -> None:
    raw = (
        "Moisture was dried to &lt;3 wt%.\u200b\n"
        "Hydro-\ngenolysis of beta-O-4 linkages and propan-1-ol at catalyst-to-biomass "
        "ratio 0.10 g/g\u00a0yielded 44.2 wt%."
    )
    cleaned, transforms = clean_scientific_text(raw)
    assert "<3 wt%" in cleaned
    assert "&lt;" not in cleaned
    assert "Hydrogenolysis" in cleaned
    assert "beta-O-4" in cleaned
    assert "propan-1-ol" in cleaned
    assert "catalyst-to-biomass" in cleaned
    assert "44.2 wt%" in cleaned
    assert "html_unescape" in transforms
    assert "strip_invisible_chars" in transforms
    assert "dehyphenate_line_break" in transforms


def test_split_scientific_sentences_protects_abbreviations() -> None:
    text = (
        "As shown in Fig. 1, yields reached 44.2 wt% (cf. Table 1, e.g. Ru/C vs. Pd/C). "
        "A. Researcher et al. pressurized the vessel to 4.0 MPa H2. "
        "Delignification was 82.0%."
    )
    sents = split_scientific_sentences(text)
    assert len(sents) == 3
    assert sents[0].startswith("As shown in Fig. 1")
    assert sents[1].startswith("A. Researcher et al.")
    assert sents[2] == "Delignification was 82.0%."


def test_extract_table_and_figure_refs() -> None:
    text = (
        "Results in Tables 1–3 and Table S1 agree with Fig. 1a, Figs. 2 and 3, "
        "and Scheme 1."
    )
    t_refs, f_refs = extract_table_and_figure_refs(text)
    assert t_refs == ["Table 1", "Table 2", "Table 3", "Table S1"]
    assert f_refs == ["Figure 1", "Figure 2", "Figure 3", "Scheme 1"]


def test_canonical_section_classification_edge_cases() -> None:
    # Paper title containing "Reductive Catalytic Fractionation" must stay Front Matter
    assert (
        classify_canonical_section(
            ["Reductive Catalytic Fractionation of Birch Sawdust over Supported Catalysts"],
            "A. Researcher, B. Scientist",
            page_number=1,
            seen_major_section=False,
        )
        == "Front Matter"
    )
    # Inline abstract paragraph under paper title heading
    assert (
        classify_canonical_section(
            ["Reductive Catalytic Fractionation of Birch Sawdust over Supported Catalysts"],
            "Abstract: RCF of birch sawdust gave 44.2 wt% monomers.",
            page_number=1,
            seen_major_section=False,
        )
        == "Abstract"
    )
    # Subsection inside Results & Discussion must inherit Results & Discussion
    assert (
        classify_canonical_section(
            ["3. Results and Discussion", "3.2. Catalyst Characterization after Reaction"],
            "TEM showed minimal sintering.",
            page_number=5,
            seen_major_section=True,
        )
        == "Results & Discussion"
    )
    # Subsection inside Experimental Methods
    assert (
        classify_canonical_section(
            ["2. Experimental Methods", "2.2. Reductive Catalytic Fractionation"],
            "2.0 g birch sawdust and 40 mL MeOH.",
            page_number=2,
            seen_major_section=True,
        )
        == "Experimental Methods"
    )


def _make_doc_with_large_table_and_orphans() -> ParsedDocument:
    rows = [
        [f"R{i}", "Ru/C" if i % 2 == 0 else "Pd/C", "250", "4.0", f"{35.0 + i:.1f}", "wt% KL"]
        for i in range(1, 21)
    ]
    headers = ["Run", "Catalyst", "T (°C)", "P_H2 (MPa)", "Monomers", "Basis"]
    raw_md = "\n".join(
        ["| " + " | ".join(headers) + " |", "| --- | --- | --- | --- | --- | --- |"]
        + ["| " + " | ".join(r) + " |" for r in rows]
    )

    blocks = [
        TextBlock(
            element_id="p_hdr",
            paper_id="synth_tbl_01",
            block_type="page_header",
            reading_order=0,
            page_number=1,
            text="Green Chem., 2024, Running Header",
            source_backend="docling",
        ),
        TextBlock(
            element_id="h1",
            paper_id="synth_tbl_01",
            block_type="heading",
            reading_order=1,
            page_number=1,
            heading_level=1,
            text="2. Experimental Methods",
            source_backend="docling",
        ),
        TextBlock(
            element_id="h2",
            paper_id="synth_tbl_01",
            block_type="heading",
            reading_order=2,
            page_number=1,
            heading_level=1,  # Deliberately flat level like Docling
            text="2.1. Biomass Preparation",
            source_backend="docling",
        ),
        TextBlock(
            element_id="b_meth",
            paper_id="synth_tbl_01",
            block_type="paragraph",
            reading_order=3,
            page_number=1,
            text="Poplar sawdust (0.25-0.50 mm) contained 22.1 wt% Klason lignin.",
            source_backend="docling",
        ),
        TextBlock(
            element_id="h3",
            paper_id="synth_tbl_01",
            block_type="heading",
            reading_order=4,
            page_number=2,
            heading_level=1,
            text="3. Results and Discussion",
            source_backend="docling",
        ),
        TextBlock(
            element_id="b_res",
            paper_id="synth_tbl_01",
            block_type="paragraph",
            reading_order=5,
            page_number=2,
            text="Table 1 summarizes 20 individual RCF runs. Figure 1 plots monomer selectivity.",
            source_backend="docling",
        ),
        TextBlock(
            element_id="b_orphan_cap",
            paper_id="synth_tbl_01",
            block_type="paragraph",
            reading_order=6,
            page_number=2,
            text="Table 1. Screening of 20 poplar RCF runs over Ru/C and Pd/C catalysts.",
            source_backend="docling",
        ),
        # Table sits at reading_order=7
        TextBlock(
            element_id="b_orphan_fn",
            paper_id="synth_tbl_01",
            block_type="paragraph",
            reading_order=8,
            page_number=2,
            text="a Yields calculated on Klason lignin (KL) basis unless stated otherwise.",
            source_backend="docling",
        ),
        TextBlock(
            element_id="b_fig_cap",
            paper_id="synth_tbl_01",
            block_type="paragraph",
            reading_order=9,
            page_number=2,
            text="Figure 1. Monomer selectivity across RCF runs R1-R20.",
            source_backend="docling",
        ),
        TextBlock(
            element_id="h_ref",
            paper_id="synth_tbl_01",
            block_type="heading",
            reading_order=10,
            page_number=3,
            heading_level=1,
            text="References",
            source_backend="docling",
        ),
        TextBlock(
            element_id="b_ref",
            paper_id="synth_tbl_01",
            block_type="reference",
            reading_order=11,
            page_number=3,
            text="1. Author, A. Journal, 2020, 12, 345.",
            source_backend="docling",
        ),
    ]

    table = ExtractedTable(
        table_id="synth_tbl_01_tbl01",
        paper_id="synth_tbl_01",
        label=NOT_REPORTED,
        caption=NOT_REPORTED,
        footnotes=[],
        page_number=2,
        reading_order=7,
        section_path=["3. Results and Discussion"],
        markdown=raw_md,
        headers=headers,
        rows=rows,
        source_backend="docling",
    )

    return ParsedDocument(
        ingested_at_utc=datetime.now(timezone.utc),
        parser_backend="docling",
        metadata=PaperMetadata(
            paper_id="synth_tbl_01",
            source_filename="synth.pdf",
            source_path="/tmp/synth.pdf",
            file_sha256="a" * 64,
            file_size_bytes=1234,
            page_count=3,
            title="Synthetic Large Table Test",
            publication_year=2024,
            doi="10.1000/SYNTH.2024.01",
        ),
        blocks=blocks,
        tables=[table],
        figures=[],
        quality=ParseQualityMetrics(
            total_text_chars=500,
            total_blocks=len(blocks),
            total_tables=1,
            total_figures=0,
            total_headings=4,
            tables_with_captions=0,
            tables_with_footnotes=0,
            figures_with_captions=0,
            parse_duration_seconds=0.1,
        ),
    )


def test_orphan_linking_hierarchy_and_row_group_table_splitting() -> None:
    doc = _make_doc_with_large_table_and_orphans()
    cfg = ChunkingConfig(table_max_tokens=220)
    processed = preprocess_and_chunk_document(doc, config=cfg)

    # Boilerplate & references dropped
    assert processed.stats.blocks_dropped_boilerplate == 1
    assert processed.stats.blocks_dropped_references == 1
    assert all(c.canonical_section != "References" for c in processed.chunks)

    # Flat Docling heading reconstructed cleanly
    meth_chunks = [c for c in processed.chunks if c.canonical_section == "Experimental Methods"]
    assert len(meth_chunks) == 1
    assert meth_chunks[0].section_path == ["2. Experimental Methods", "2.1. Biomass Preparation"]

    # Orphan caption & footnote recovered onto Table 1
    assert len(processed.linked_tables) == 1
    lt = processed.linked_tables[0]
    assert lt.label == "Table 1"
    assert lt.caption_recovered_from_block_id == "b_orphan_cap"
    assert lt.footnote_recovered_from_block_ids == ["b_orphan_fn"]
    assert lt.has_yield_basis_cue is True
    assert "b_res" in lt.referencing_element_ids
    assert any("Table 1 summarizes 20 individual RCF runs" in s for s in lt.referencing_snippets)

    # Paragraph-emitted Figure 1 recovered & linked
    assert len(processed.linked_figures) == 1
    lf = processed.linked_figures[0]
    assert lf.label == "Figure 1"
    assert lf.recovered_from_block_id == "b_fig_cap"
    assert "b_res" in lf.referencing_element_ids

    # Oversized table split strictly on complete data-row boundaries
    row_groups = [c for c in processed.chunks if c.chunk_type == "table_row_group"]
    assert len(row_groups) >= 2
    covered_rows = [r for c in row_groups for r in c.row_indices]
    assert covered_rows == list(range(20))
    for grp in row_groups:
        assert "Table 1. Screening of 20 poplar RCF runs" in grp.text
        assert "| Run | Catalyst | T (°C) |" in grp.text
        assert "Klason lignin (KL) basis" in grp.text
        assert grp.table_ids == ["synth_tbl_01_tbl01"]


def test_end_to_end_pymupdf_pipeline_and_cli(tmp_path: Path) -> None:
    parser = ScientificPDFParser()
    parsed = parser.parse(FIXTURE_PDF, backend="pymupdf")
    parsed_path = tmp_path / f"{parsed.metadata.paper_id}.json"
    parsed_path.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")

    out_dir = tmp_path / "chunks"
    rc = run_chunker_main(["--input", str(parsed_path), "--output-dir", str(out_dir)])
    assert rc == 0

    preprocessed_path = out_dir / f"{parsed.metadata.paper_id}_preprocessed.json"
    jsonl_path = out_dir / "conventional_chunks.jsonl"
    manifest_path = out_dir / "chunking_manifest.json"
    assert preprocessed_path.exists()
    assert jsonl_path.exists()
    assert manifest_path.exists()

    proc = PreprocessedDocument.model_validate_json(preprocessed_path.read_text(encoding="utf-8"))
    assert proc.stats.abstract_chunks >= 1
    assert proc.stats.methods_chunks >= 1
    assert proc.stats.results_chunks >= 1
    assert proc.stats.table_chunks == 1
    assert proc.linked_tables[0].label == "Table 1"
    assert proc.linked_tables[0].has_yield_basis_cue is True
    assert proc.linked_tables[0].referencing_snippets
    assert all(c.doi == "10.1039/D4GC99999X" for c in proc.chunks)

    # Ensure every JSONL line validates cleanly as TrackedChunk
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == len(proc.chunks)
    reloaded = [TrackedChunk.model_validate(json.loads(ln)) for ln in lines]
    assert all(c.chunk_id for c in reloaded)


@pytest.mark.skipif(
    importlib.util.find_spec("docling") is None,
    reason="IBM Docling is not installed.",
)
def test_end_to_end_docling_pipeline() -> None:
    parser = ScientificPDFParser()
    parsed = parser.parse(FIXTURE_PDF, backend="docling")
    proc = preprocess_and_chunk_document(parsed)

    # Title must not misclassify author line as Experimental Methods
    assert all(
        "A. Researcher" not in c.text or c.canonical_section == "Front Matter"
        for c in proc.chunks
    )
    # Reconstructed hierarchy fixes Docling's flat level=1 numbered headings
    meth_paths = [c.section_path for c in proc.chunks if c.canonical_section == "Experimental Methods"]
    assert any("2. Experimental Methods" in p and "2.1. Biomass Preparation" in p for p in meth_paths)
    assert any("2. Experimental Methods" in p and "2.2. Reductive Catalytic Fractionation" in p for p in meth_paths)
    # HTML entity unescaped cleanly in cleaned text
    assert any("<3 wt%" in c.text for c in proc.chunks)
    # Abstract, Methods, Results, Table 1, and recovered Figure 1 all present
    assert proc.stats.abstract_chunks == 1
    assert proc.stats.methods_chunks >= 1
    assert proc.stats.table_chunks == 1
    assert proc.linked_tables[0].label == "Table 1"
    assert proc.linked_tables[0].footnotes
    assert proc.linked_tables[0].referencing_snippets
    assert proc.stats.figures_recovered_from_paragraphs == 1
    assert proc.linked_figures[0].label == "Figure 1"
    # No duplicate caption inside Table 1 chunk text
    tbl_chunk = next(c for c in proc.chunks if c.chunk_type == "table")
    assert tbl_chunk.text.count("Table 1. Synthetic catalyst screening") == 1
    assert tbl_chunk.row_indices == [0, 1, 2]
