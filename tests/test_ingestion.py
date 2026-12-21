"""Verification tests for Module 1 (schemas, config, PDF parser, and CLI).

Generates a realistic 2-page, two-column synthetic RCF paper PDF using PyMuPDF
so tests run reproducibly without relying on copyrighted papers in
``data/raw_papers/``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pymupdf
import pytest

from scripts.run_ingestion import main as run_ingestion_main
from src.config import get_settings
from src.ingestion.pdf_parser import (
    ScientificPDFParser,
    compute_file_sha256,
    generate_paper_id,
)
from src.schemas.document import NOT_REPORTED, ParsedDocument


def _put_text(
    page: pymupdf.Page,
    rect: tuple[float, float, float, float],
    text: str,
    **kwargs: object,
) -> None:
    rc = page.insert_textbox(pymupdf.Rect(*rect), text, **kwargs)
    assert rc >= 0, f"Text overflowed box {rect} (rc={rc}): {text[:50]!r}"


def build_synthetic_rcf_pdf(output_path: Path) -> Path:
    """Create a synthetic two-column RCF scientific paper PDF with a table and figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.set_metadata(
        {
            "title": (
                "Synthetic Test: Reductive Catalytic Fractionation of Birch Sawdust "
                "over Supported Metal Catalysts"
            ),
            "author": "A. Researcher; B. Scientist",
            "subject": "DOI: 10.1039/D4GC99999X",
            "keywords": "lignin depolymerization; RCF; birch; Ru/C; synthetic fixture",
            "creationDate": "D:20240515120000Z",
        }
    )

    # ---------------- Page 1: Title + Two-column text ----------------
    p1 = doc.new_page(width=612, height=792)

    # Spanning header / title / abstract
    _put_text(
        p1,
        (42, 30, 570, 52),
        "Synthetic Test Journal, 2024, 26, 1001-1002 | DOI: 10.1039/D4GC99999X",
        fontsize=8.5,
        fontname="helv",
    )
    _put_text(
        p1,
        (42, 54, 570, 108),
        "Reductive Catalytic Fractionation of Birch Sawdust\nover Supported Metal Catalysts",
        fontsize=15,
        fontname="hebo",
    )
    _put_text(
        p1,
        (42, 110, 570, 134),
        "A. Researcher, B. Scientist  |  Accepted 12 April 2024  |  © 2024 Synthetic Fixture",
        fontsize=9,
        fontname="helv",
    )
    _put_text(
        p1,
        (42, 138, 570, 206),
        "Abstract: Reductive catalytic fractionation (RCF) of debarked birch sawdust "
        "(Klason lignin 20.4 wt%) was evaluated in methanol at 250 °C and 4.0 MPa H2 "
        "(cold pressure) for 3 h. Over 5 wt% Ru/C, lignin monomer yield reached "
        "44.2 wt% on Klason lignin basis. All numbers in this file are synthetic test data.",
        fontsize=9.2,
        fontname="helv",
    )

    # Left column
    _put_text(p1, (42, 218, 292, 240), "1. Introduction", fontsize=11, fontname="hebo")
    _put_text(
        p1,
        (42, 242, 292, 418),
        "LEFT_COL_MARKER_1 Lignin valorization enables renewable aromatic monomers "
        "such as propylguaiacol and propylsyringol. Conventional Kraft pulping causes "
        "irreversible condensation of beta-O-4 ether linkages.\n\n"
        "LEFT_COL_MARKER_2 In contrast, reductive catalytic fractionation extracts "
        "native lignin oligomers into a protic solvent and hydrogenolyzes reactive "
        "intermediates immediately over a heterogeneous metal catalyst.",
        fontsize=9.2,
        fontname="helv",
    )
    _put_text(
        p1,
        (42, 428, 292, 452),
        "2. Experimental Methods",
        fontsize=11,
        fontname="hebo",
    )
    _put_text(
        p1,
        (42, 454, 292, 650),
        "2.1. Biomass Preparation\n"
        "Debarked birch sawdust (particle size 0.25-0.50 mm) contained 20.4 wt% Klason "
        "lignin, 41.2 wt% glucan, and 21.8 wt% xylan on a dry biomass basis. Moisture "
        "content was dried to <3 wt% prior to reaction.",
        fontsize=9.2,
        fontname="helv",
    )

    # Right column
    _put_text(
        p1,
        (320, 218, 570, 242),
        "2.2. Reductive Catalytic Fractionation",
        fontsize=10.5,
        fontname="hebo",
    )
    _put_text(
        p1,
        (320, 244, 570, 490),
        "RIGHT_COL_MARKER_1 Reactions were conducted in a 100 mL stainless-steel Parr "
        "batch autoclave loaded with 2.0 g dry birch sawdust, 0.20 g catalyst "
        "(catalyst-to-biomass ratio 0.10 g/g), and 40 mL methanol.\n\n"
        "RIGHT_COL_MARKER_2 The reactor was purged three times with H2, pressurized to "
        "4.0 MPa H2 at room temperature, heated to 250 °C (stirring 700 rpm), and held "
        "for 3 h. Product yields are reported as wt% based on Klason lignin unless noted.",
        fontsize=9.2,
        fontname="helv",
    )
    _put_text(
        p1,
        (320, 502, 570, 528),
        "3. Results and Discussion",
        fontsize=11,
        fontname="hebo",
    )
    _put_text(
        p1,
        (320, 530, 570, 690),
        "RIGHT_COL_MARKER_3 Table 1 compares three catalysts tested under identical "
        "methanol RCF conditions. Ru/C achieved the highest monomer yield (44.2 wt% "
        "on Klason lignin) with 82.0% delignification, whereas Pd/C favored "
        "dihydroconiferyl and dihydrosinapyl alcohol selectivity.",
        fontsize=9.2,
        fontname="helv",
    )

    # ---------------- Page 2: Bordered Scientific Table + Caption + Figure ----------------
    p2 = doc.new_page(width=612, height=792)
    _put_text(
        p2,
        (42, 34, 570, 74),
        "Table 1. Synthetic catalyst screening for birch sawdust RCF at 250 °C, 4.0 MPa H2, "
        "3 h in methanol (100 mL batch autoclave).",
        fontsize=9.5,
        fontname="hebo",
    )

    # Draw crisp bordered table grid (generous row height for 2-line headers)
    col_x = [42, 86, 168, 234, 324, 412, 496, 570]
    row_y = [80, 122, 148, 174, 200]
    table_data = [
        [
            "Run",
            "Catalyst",
            "Metal\n(wt%)",
            "Lignin Oil\n(wt% KL)a",
            "Monomers\n(wt% KL)a",
            "Delignif.\n(%)",
            "Major Product",
        ],
        ["R1", "Ru/C", "5.0", "68.5", "44.2", "82.0", "Propylsyringol"],
        ["R2", "Pd/C", "5.0", "64.1", "39.8", "78.5", "Propanol-syringol"],
        ["R3", "Ni/Al2O3", "10.0", "51.0", "28.4", "Not Reported", "Propylguaiacol"],
    ]

    for y in row_y:
        p2.draw_line((col_x[0], y), (col_x[-1], y), color=(0, 0, 0), width=0.8)
    for x in col_x:
        p2.draw_line((x, row_y[0]), (x, row_y[-1]), color=(0, 0, 0), width=0.8)

    for r_idx, row in enumerate(table_data):
        font = "hebo" if r_idx == 0 else "helv"
        for c_idx, cell in enumerate(row):
            _put_text(
                p2,
                (
                    col_x[c_idx] + 3,
                    row_y[r_idx] + 4,
                    col_x[c_idx + 1] - 3,
                    row_y[r_idx + 1] - 2,
                ),
                cell,
                fontsize=8.0,
                fontname=font,
            )

    # Table footnotes directly below
    _put_text(
        p2,
        (42, 208, 570, 246),
        "a Yields reported as wt% on Klason lignin (KL) basis unless otherwise stated. "
        "Note: Run R3 delignification was omitted intentionally as a missing-data test.",
        fontsize=8.0,
        fontname="helv",
    )

    # Simple vector box representing Figure 1
    p2.draw_rect(pymupdf.Rect(110, 270, 502, 400), color=(0.2, 0.2, 0.2), width=0.8)
    _put_text(
        p2,
        (150, 322, 460, 352),
        "[Synthetic Placeholder Graphic: Monomer Yield Bar Chart]",
        fontsize=9,
        fontname="helv",
        align=pymupdf.TEXT_ALIGN_CENTER,
    )
    _put_text(
        p2,
        (42, 410, 570, 444),
        "Figure 1. Illustrative phenolic monomer distribution (propylguaiacol, "
        "propylsyringol, dihydroconiferyl alcohol) for birch RCF runs R1-R3.",
        fontsize=8.8,
        fontname="helv",
    )

    _put_text(
        p2,
        (42, 462, 570, 488),
        "4. Conclusions",
        fontsize=11,
        fontname="hebo",
    )
    _put_text(
        p2,
        (42, 492, 570, 558),
        "Supported Ru/C achieved the highest monomer yield in this synthetic fixture "
        "under methanol RCF conditions at 250 °C and 4.0 MPa H2. This synthetic PDF "
        "exists exclusively for automated ingestion verification.",
        fontsize=9.2,
        fontname="helv",
    )

    doc.save(output_path)
    doc.close()
    return output_path


def build_blank_scanned_pdf(output_path: Path) -> Path:
    """Create a 2-page PDF with zero extractable text to test scanned-PDF detection."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for _ in range(2):
        page = doc.new_page(width=612, height=792)
        page.draw_rect(pymupdf.Rect(50, 50, 550, 740), color=(0.5, 0.5, 0.5), width=1.0)
    doc.save(output_path)
    doc.close()
    return output_path


def test_settings_locked_defaults() -> None:
    settings = get_settings()
    assert settings.docling_do_ocr is False
    assert settings.docling_do_table_structure is True
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.corpus_max_papers == 20


def test_pymupdf_fallback_parsing_and_provenance(tmp_path: Path) -> None:
    pdf_path = build_synthetic_rcf_pdf(tmp_path / "synthetic_rcf_paper.pdf")
    parser = ScientificPDFParser()
    doc = parser.parse(pdf_path, backend="pymupdf")

    # Schema & metadata audit
    assert doc.parser_backend == "pymupdf_fallback"
    assert doc.metadata.doi == "10.1039/D4GC99999X"
    assert doc.metadata.publication_year == 2024
    assert "Birch Sawdust" in doc.metadata.title
    assert doc.metadata.authors == ["A. Researcher", "B. Scientist"]
    assert doc.metadata.page_count == 2
    assert doc.quality.has_doi is True
    assert doc.quality.has_year is True
    assert doc.quality.likely_scanned_pdf is False

    # Multi-column reading order check: all LEFT_COL_MARKER items precede RIGHT_COL_MARKER items
    page1_text = "\n".join(b.text for b in doc.blocks if b.page_number == 1)
    assert page1_text.index("LEFT_COL_MARKER_1") < page1_text.index("LEFT_COL_MARKER_2")
    assert page1_text.index("LEFT_COL_MARKER_2") < page1_text.index("RIGHT_COL_MARKER_1")
    assert page1_text.index("RIGHT_COL_MARKER_1") < page1_text.index("RIGHT_COL_MARKER_3")

    # Table preservation check (headers, rows, units/basis, caption, footnotes)
    assert len(doc.tables) == 1
    tbl = doc.tables[0]
    assert tbl.page_number == 2
    assert tbl.label == "Table 1"
    assert "Synthetic catalyst screening" in tbl.caption
    assert tbl.num_rows == 3
    assert tbl.num_cols == 7
    assert any("Lignin Oil" in h and "KL" in h for h in tbl.headers)
    assert any("Monomers" in h and "KL" in h for h in tbl.headers)
    assert any("Klason lignin" in fn for fn in tbl.footnotes)
    assert "Ru/C" in tbl.markdown
    assert "44.2" in tbl.markdown
    assert "Not Reported" in tbl.markdown

    # Figure caption preservation
    assert len(doc.figures) == 1
    assert doc.figures[0].label == "Figure 1"
    assert doc.figures[0].page_number == 2

    # Pydantic JSON round-trip
    restored = ParsedDocument.model_validate_json(doc.model_dump_json())
    assert restored.metadata.paper_id == doc.metadata.paper_id
    assert restored.tables[0].table_id == tbl.table_id
    assert restored.page_texts[1]


def test_scanned_pdf_detection(tmp_path: Path) -> None:
    pdf_path = build_blank_scanned_pdf(tmp_path / "scanned_empty.pdf")
    parser = ScientificPDFParser()
    doc = parser.parse(pdf_path, backend="pymupdf")
    assert doc.quality.likely_scanned_pdf is True
    assert doc.quality.pages_without_text == [1, 2]
    assert doc.metadata.doi == NOT_REPORTED
    assert doc.metadata.publication_year is None
    assert any("scanned PDF" in w for w in doc.warnings)


def test_cli_end_to_end_and_caching(tmp_path: Path) -> None:
    pdf_path = build_synthetic_rcf_pdf(tmp_path / "cli_sample.pdf")
    out_dir = tmp_path / "parsed"

    rc1 = run_ingestion_main(
        ["--input", str(pdf_path), "--output-dir", str(out_dir), "--backend", "pymupdf"]
    )
    assert rc1 == 0

    sha = compute_file_sha256(pdf_path)
    paper_id = generate_paper_id(pdf_path, sha)
    assert (out_dir / f"{paper_id}.json").exists()
    assert (out_dir / f"{paper_id}.md").exists()
    manifest_path = out_dir / "ingestion_manifest.json"
    assert manifest_path.exists()

    # Second run without --overwrite must hit SHA-256 cache
    rc2 = run_ingestion_main(
        ["--input", str(pdf_path), "--output-dir", str(out_dir), "--backend", "pymupdf"]
    )
    assert rc2 == 0
    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert '"skipped_cached": 1' in manifest_text


@pytest.mark.skipif(
    importlib.util.find_spec("docling") is None,
    reason="IBM Docling is not installed in this Python environment.",
)
def test_docling_primary_parsing(tmp_path: Path) -> None:
    pdf_path = build_synthetic_rcf_pdf(tmp_path / "docling_sample.pdf")
    parser = ScientificPDFParser()
    doc = parser.parse(pdf_path, backend="docling")
    assert doc.parser_backend == "docling"
    assert doc.metadata.doi == "10.1039/D4GC99999X"
    assert len(doc.tables) >= 1
    assert "Ru/C" in doc.tables[0].markdown
    assert "44.2" in doc.tables[0].markdown
    assert doc.quality.total_blocks >= 4


if __name__ == "__main__":
    fixture_path = (
        Path(__file__).resolve().parent / "fixtures" / "synthetic_rcf_paper.pdf"
    )
    created = build_synthetic_rcf_pdf(fixture_path)
    print(f"Created synthetic fixture: {created}")
