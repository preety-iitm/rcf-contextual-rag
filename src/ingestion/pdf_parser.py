"""Dual-engine scientific PDF parser for Biomass Valorization / RCF literature.

Architecture (locked):
1. Primary parser: local IBM ``docling`` (``do_ocr=False``,
   ``do_table_structure=True``) for multi-column reading order, section
   hierarchy, captions, and Markdown tables.
2. Companion / fallback parser: ``pymupdf`` (``fitz``) for fast metadata,
   DOI, publication year extraction, scanned-PDF detection, per-page text
   snapshots, and fallback parsing when Docling is unavailable or fails.

Strict scientific traceability:
- Never infers or fabricates missing metadata or table cells.
- Preserves exact verbatim text, units, symbols, footnotes, Markdown tables,
  reading order, page numbers, and bounding boxes.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import logging
import re
import statistics
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pymupdf  # PyMuPDF

from src.config import Settings, get_settings
from src.schemas.document import (
    NOT_REPORTED,
    BlockType,
    BoundingBox,
    CoordOrigin,
    ExtractedFigure,
    ExtractedTable,
    PaperMetadata,
    ParsedDocument,
    ParseQualityMetrics,
    ParserBackend,
    TextBlock,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns (conservative, high-precision for scientific PDFs)
# ---------------------------------------------------------------------------
_DOI_RE = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/|doi\s*[:\s]\s*)?"
    r"(10\.\d{4,9}/[^\s\"'<>\]\}]+)",
    re.IGNORECASE,
)
_TABLE_LABEL_RE = re.compile(
    r"^\s*(Table\s+[A-Z]?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_FIGURE_LABEL_RE = re.compile(
    r"^\s*((?:Figure|Fig\.?|Scheme|Chart)\s+[A-Z]?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_YEAR_CONTEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:©|copyright|\(c\))\s*(19[89]\d|20[0-3]\d)\b", re.IGNORECASE),
    re.compile(
        r"(?:published(?:\s+online)?|available\s+online|accepted|issued)"
        r"[^.\n]{0,30}?\b(19[89]\d|20[0-3]\d)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:vol\.?|volume)\s*\d+[^.\n]{0,25}?\b(19[89]\d|20[0-3]\d)\b", re.IGNORECASE),
    re.compile(r",\s*(19[89]\d|20[0-3]\d)\s*,", re.IGNORECASE),
)
_PDF_DATE_RE = re.compile(r"D:(19[89]\d|20[0-3]\d)")
_GENERIC_TITLE_RE = re.compile(
    r"^(?:untitled|microsoft\s+word|document\d*|layout|article|manuscript|"
    r"pii:.*|doi:.*|.*\.pdf|.*\.docx?)$",
    re.IGNORECASE,
)
_TABLE_FOOTNOTE_START_RE = re.compile(
    r"^(?:\[[a-z0-9]\]\s+|[a-z]\s|[a-z]\)|[a-z]\.|[\*\†\‡\§]+|notes?\s*:|"
    r"reaction\s+conditions?\s*:|conditions?\s*:|n\.?d\.?\s*[:=]|"
    r"b\.?d\.?l\.?\s*[:=]|wt%\s+(?:on|based\s+on))",
    re.IGNORECASE,
)


def is_publisher_cover_page(page_text: str, page_index: int, page_count: int) -> bool:
    """Return True if PDF page 1 is strictly a publisher graphical cover/banner page.

    Skips Wiley ChemSusChem cover pages (0–150 chars or pure cover metadata)
    while never skipping full article first pages such as Brienza 2023.
    """
    if page_index != 0 or page_count <= 1:
        return False
    cleaned = (page_text or "").strip()
    if len(cleaned) < 150:
        return True
    low = cleaned.lower()
    if len(cleaned) < 600 and any(
        marker in low
        for marker in ("chemsuschem", "front cover", "inside cover", "cover feature", "wiley-vch")
    ):
        if not any(kw in low for kw in ("abstract", "introduction", "experimental", "doi:")):
            return True
    return False
_REF_HEADER_RE = re.compile(
    r"^(?:\d+\.?\s*)?(?:references|bibliography|literature\s+cited)\s*$",
    re.IGNORECASE,
)
_MIN_PAGE_TEXT_CHARS = 25


# ---------------------------------------------------------------------------
# File identity & package version helpers
# ---------------------------------------------------------------------------
def compute_file_sha256(pdf_path: Path) -> str:
    """Compute hex-encoded SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with pdf_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def generate_paper_id(pdf_path: Path, file_sha256: str) -> str:
    """Build a deterministic, collision-resistant paper identifier."""
    slug = re.sub(r"[^a-z0-9]+", "_", pdf_path.stem.lower()).strip("_")
    if not slug:
        slug = "paper"
    slug = slug[:40].rstrip("_")
    return f"{slug}_{file_sha256[:8]}"


def _get_package_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _clean_doi(raw_match: str) -> str | None:
    doi = raw_match.strip()
    # Strip trailing punctuation without breaking balanced parentheses inside DOIs.
    while doi and doi[-1] in ".,;:!?\"'[]{}":
        doi = doi[:-1]
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1]
    while doi and doi[-1] in ".,;:":
        doi = doi[:-1]
    if not re.match(r"^10\.\d{4,9}/\S+$", doi):
        return None
    if len(doi) < 7:
        return None
    return doi


def _extract_doi_from_text(text: str) -> str | None:
    for match in _DOI_RE.finditer(text):
        cleaned = _clean_doi(match.group(1))
        if cleaned:
            return cleaned
    return None


def _is_valid_year(year: int) -> bool:
    current_max = max(datetime.now(timezone.utc).year + 1, 2030)
    return 1980 <= year <= current_max


def _parse_xmp_metadata(xml_text: str) -> dict[str, Any]:
    """Extract standard Dublin Core / PRISM / PDFX fields from XMP XML."""
    parsed: dict[str, Any] = {}
    if not xml_text or not xml_text.strip():
        return parsed
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return parsed

    def local_name(tag: str) -> str:
        return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()

    creators: list[str] = []
    for elem in root.iter():
        name = local_name(elem.tag)
        text = (elem.text or "").strip()
        if name == "doi" and text and "doi" not in parsed:
            cleaned = _extract_doi_from_text(text)
            if cleaned:
                parsed["doi"] = cleaned
        elif name == "identifier" and text and "doi" not in parsed and "10." in text:
            cleaned = _extract_doi_from_text(text)
            if cleaned:
                parsed["doi"] = cleaned
        elif name == "publicationname" and text and "journal" not in parsed:
            parsed["journal"] = text
        elif name in {"coverdate", "publicationdate", "date"} and text and "year" not in parsed:
            ym = re.search(r"\b(19[89]\d|20[0-3]\d)\b", text)
            if ym and _is_valid_year(int(ym.group(1))):
                parsed["year"] = int(ym.group(1))
        elif name == "title" and "title" not in parsed:
            alt_texts = [
                (li.text or "").strip()
                for li in elem.iter()
                if local_name(li.tag) == "li" and (li.text or "").strip()
            ]
            candidate = alt_texts[0] if alt_texts else text
            if candidate and not _GENERIC_TITLE_RE.match(candidate):
                parsed["title"] = candidate
        elif name == "creator":
            li_items = [
                (li.text or "").strip()
                for li in elem.iter()
                if local_name(li.tag) == "li" and (li.text or "").strip()
            ]
            if li_items:
                creators.extend(li_items)
            elif text:
                creators.append(text)
    if creators:
        parsed["authors"] = list(dict.fromkeys(creators))
    return parsed


def _split_authors(raw_author: str) -> list[str]:
    text = raw_author.strip()
    if not text:
        return []
    if ";" in text:
        parts = [p.strip() for p in text.split(";")]
    elif " and " in text:
        parts = [p.strip() for p in re.split(r",\s+and\s+|\s+and\s+", text)]
    elif "," in text:
        comma_parts = [p.strip() for p in text.split(",") if p.strip()]
        # If there are 2 short tokens, it might be "Last, First"; keep intact.
        if len(comma_parts) == 2 and all(" " not in p for p in comma_parts):
            parts = [text]
        else:
            parts = comma_parts
    else:
        parts = [text]
    return [p for p in parts if p]


def _guess_title_from_page_one(page: pymupdf.Page) -> str | None:
    """Select largest prominent text span block on upper half of page 1."""
    page_dict = page.get_text("dict")
    page_h = float(page.rect.height) or 792.0
    candidates: list[tuple[float, float, str]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        bbox = block.get("bbox", (0, 0, 0, 0))
        if bbox[1] > page_h * 0.55:
            continue
        lines_text: list[str] = []
        sizes: list[float] = []
        for line in block.get("lines", []):
            span_strs = []
            for span in line.get("spans", []):
                t = span.get("text", "")
                if t.strip():
                    span_strs.append(t)
                    sizes.append(float(span.get("size", 0.0)))
            joined = "".join(span_strs).strip()
            if joined:
                lines_text.append(joined)
        full_text = re.sub(r"\s+", " ", " ".join(lines_text)).strip()
        if not full_text or len(full_text) < 12 or len(full_text) > 350:
            continue
        if not sizes:
            continue
        if _GENERIC_TITLE_RE.match(full_text):
            continue
        if re.match(r"^(?:doi|https?://|received|accepted|abstract|keywords)\b", full_text, re.I):
            continue
        median_size = statistics.median(sizes)
        candidates.append((round(median_size, 2), -float(bbox[1]), full_text))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def _extract_label(text: str, pattern: re.Pattern[str]) -> str:
    if not text or text == NOT_REPORTED:
        return NOT_REPORTED
    match = pattern.match(text)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else NOT_REPORTED


def _escape_md_cell(value: str) -> str:
    cleaned = re.sub(r"\s*\n\s*", " ", value).strip()
    return cleaned.replace("|", "\\|")


def _grid_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Render headers and data rows into a GFM Markdown table preserving cell text."""
    max_cols = max([len(headers)] + [len(r) for r in rows] + [0])
    if max_cols == 0:
        return ""
    norm_headers = headers + [""] * (max_cols - len(headers))
    if not any(h.strip() for h in norm_headers) and rows:
        norm_headers = [f"Col_{i + 1}" for i in range(max_cols)]
    header_line = "| " + " | ".join(_escape_md_cell(h) for h in norm_headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
    body_lines = []
    for row in rows:
        padded = row + [""] * (max_cols - len(row))
        body_lines.append("| " + " | ".join(_escape_md_cell(c) for c in padded) + " |")
    return "\n".join([header_line, sep_line, *body_lines])


def _split_markdown_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    cells = re.split(r"(?<!\\)\|", stripped)
    return [c.replace("\\|", "|").strip() for c in cells]


def _parse_markdown_table(markdown: str) -> tuple[list[str], list[list[str]]]:
    """Parse a GFM Markdown table into ``(headers, rows)`` preserving verbatim cell text."""
    lines = [ln for ln in markdown.splitlines() if ln.strip().startswith("|")]
    if not lines:
        return [], []
    headers = _split_markdown_row(lines[0])
    data_start = 1
    if len(lines) > 1 and re.match(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$", lines[1]):
        data_start = 2
    rows = [_split_markdown_row(ln) for ln in lines[data_start:]]
    return headers, rows


def _table_data_from_docling_item(
    table_item: Any,
    markdown: str,
) -> tuple[list[str], list[list[str]]]:
    """Extract structured ``headers`` and ``rows`` from a Docling ``TableItem``."""
    data = getattr(table_item, "data", None)
    grid = getattr(data, "grid", None) if data is not None else None
    if grid:
        header_row_indices: list[int] = []
        raw_rows: list[list[str]] = []
        for r_idx, row in enumerate(grid):
            row_cells = [str(getattr(cell, "text", "") or "").strip() for cell in row]
            raw_rows.append(row_cells)
            if any(bool(getattr(cell, "column_header", False)) for cell in row):
                header_row_indices.append(r_idx)

        if header_row_indices:
            last_hdr = max(header_row_indices)
            hdr_rows = raw_rows[: last_hdr + 1]
            data_rows = raw_rows[last_hdr + 1 :]
            max_cols = max((len(r) for r in raw_rows), default=0)
            merged_headers: list[str] = []
            for c_idx in range(max_cols):
                parts = []
                for h_row in hdr_rows:
                    val = h_row[c_idx] if c_idx < len(h_row) else ""
                    if val and (not parts or parts[-1] != val):
                        parts.append(val)
                merged_headers.append(" / ".join(parts))
            return merged_headers, data_rows
        if raw_rows:
            return raw_rows[0], raw_rows[1:]

    return _parse_markdown_table(markdown)


def _update_section_path(
    section_stack: list[tuple[int, str]],
    level: int,
    heading_text: str,
) -> list[str]:
    cleaned = re.sub(r"\s+", " ", heading_text).strip()
    if not cleaned:
        return [title for _, title in section_stack]
    while section_stack and section_stack[-1][0] >= level:
        section_stack.pop()
    section_stack.append((level, cleaned))
    return [title for _, title in section_stack]


def _extract_docling_bbox(prov_item: Any, page_number: int) -> BoundingBox | None:
    bbox = getattr(prov_item, "bbox", None)
    if bbox is None:
        return None
    try:
        left = float(getattr(bbox, "l"))
        right = float(getattr(bbox, "r"))
        top = float(getattr(bbox, "t"))
        bottom = float(getattr(bbox, "b"))
        origin_obj = getattr(bbox, "coord_origin", "BOTTOMLEFT")
        origin_str = str(getattr(origin_obj, "value", origin_obj)).upper()
        coord_origin: CoordOrigin = "BOTTOMLEFT" if "BOTTOM" in origin_str else "TOPLEFT"
        return BoundingBox(
            x0=min(left, right),
            y0=min(top, bottom),
            x1=max(left, right),
            y1=max(top, bottom),
            page_number=page_number,
            coord_origin=coord_origin,
        )
    except (AttributeError, TypeError, ValueError):
        return None


def _resolve_docling_ref_texts(docling_doc: Any, refs: Any) -> list[str]:
    """Resolve Docling ``RefItem`` references (captions/footnotes) to verbatim text."""
    if not refs:
        return []
    texts: list[str] = []
    for ref in refs:
        try:
            target = ref.resolve(docling_doc)
            txt = getattr(target, "text", None)
            if txt and str(txt).strip():
                texts.append(str(txt).strip())
        except Exception:  # pragma: no cover - defensive across Docling minor versions
            continue
    return texts


def _extract_docling_caption(table_or_pic: Any, docling_doc: Any) -> str:
    caption_fn = getattr(table_or_pic, "caption_text", None)
    if callable(caption_fn):
        for kwargs in ({"doc": docling_doc}, {}):
            try:
                value = caption_fn(**kwargs)
                if value and str(value).strip():
                    return str(value).strip()
            except TypeError:
                continue
            except Exception:
                break
    ref_texts = _resolve_docling_ref_texts(docling_doc, getattr(table_or_pic, "captions", None))
    return " ".join(ref_texts).strip() if ref_texts else NOT_REPORTED


def _collect_docling_ref_ids(item: Any) -> set[str]:
    ref_ids: set[str] = set()
    for attr in ("captions", "footnotes"):
        refs = getattr(item, attr, None) or []
        for ref in refs:
            cref = getattr(ref, "cref", None)
            if isinstance(cref, str) and cref:
                ref_ids.add(cref)
    return ref_ids


# ---------------------------------------------------------------------------
# PyMuPDF metadata & fallback extraction
# ---------------------------------------------------------------------------
def extract_metadata_pymupdf(
    pdf_path: Path,
    paper_id: str,
    file_sha256: str,
) -> tuple[PaperMetadata, dict[int, str], list[int], list[str]]:
    """Extract fast bibliographic metadata, DOI, year, and per-page text via PyMuPDF."""
    warnings: list[str] = []
    metadata_source: dict[str, str] = {}
    file_size = pdf_path.stat().st_size

    with pymupdf.open(pdf_path) as doc:
        page_count = doc.page_count
        info = doc.metadata or {}
        xmp_raw = ""
        try:
            xmp_raw = doc.get_xml_metadata() or ""
        except Exception as exc:
            warnings.append(f"XMP metadata extraction failed: {exc}")
        xmp = _parse_xmp_metadata(xmp_raw)

        page_texts: dict[int, str] = {}
        pages_without_text: list[int] = []
        for idx in range(page_count):
            page_num = idx + 1
            text = doc[idx].get_text("text") or ""
            page_texts[page_num] = text
            if len(text.strip()) < _MIN_PAGE_TEXT_CHARS:
                pages_without_text.append(page_num)

        if page_count > 0:
            # Skip publisher graphical cover page (e.g., Wiley ChemSusChem p.1)
            if is_publisher_cover_page(page_texts.get(1, ""), 0, page_count):
                warnings.append("Detected publisher cover page on PDF page 1; skipped for title/body extraction.")
            metadata_source["cover_page_skipped"] = str(
                is_publisher_cover_page(page_texts.get(1, ""), 0, page_count)
            )

        first_two_pages = "\n".join(
            page_texts.get(p, "")
            for p in (1, 2, 3)
            if p in page_texts
            and not (p == 1 and is_publisher_cover_page(page_texts.get(1, ""), 0, page_count))
        )

        # Title
        raw_info_title = (info.get("title") or "").strip()
        if raw_info_title and len(raw_info_title) >= 6 and not _GENERIC_TITLE_RE.match(raw_info_title):
            title = re.sub(r"\s+", " ", raw_info_title)
            metadata_source["title"] = "pdf_info"
        elif "title" in xmp:
            title = re.sub(r"\s+", " ", xmp["title"])
            metadata_source["title"] = "xmp"
        elif page_count > 0:
            title_page_idx = 1 if (page_count > 1 and is_publisher_cover_page(page_texts.get(1, ""), 0, page_count)) else 0
            guessed = _guess_title_from_page_one(doc[title_page_idx])
            if guessed:
                title = guessed
                metadata_source["title"] = "first_page_layout"
            else:
                title = NOT_REPORTED
                metadata_source["title"] = "not_found"
        else:
            title = NOT_REPORTED
            metadata_source["title"] = "not_found"

        # Authors
        if "authors" in xmp and xmp["authors"]:
            authors = xmp["authors"]
            metadata_source["authors"] = "xmp"
        elif (info.get("author") or "").strip():
            authors = _split_authors(str(info["author"]))
            metadata_source["authors"] = "pdf_info"
        else:
            authors = []
            metadata_source["authors"] = "not_found"

        # DOI
        doi = NOT_REPORTED
        metadata_source["doi"] = "not_found"
        if "doi" in xmp:
            doi = xmp["doi"]
            metadata_source["doi"] = "xmp"
        else:
            for key in ("subject", "keywords", "title"):
                candidate = _extract_doi_from_text(str(info.get(key) or ""))
                if candidate:
                    doi = candidate
                    metadata_source["doi"] = "pdf_info"
                    break
        if doi == NOT_REPORTED:
            candidate = _extract_doi_from_text(first_two_pages)
            if candidate:
                doi = candidate
                metadata_source["doi"] = "first_page_regex"

        # Publication Year (conservative: never guess from arbitrary filename numbers)
        publication_year: int | None = None
        metadata_source["publication_year"] = "not_found"
        if "year" in xmp and _is_valid_year(int(xmp["year"])):
            publication_year = int(xmp["year"])
            metadata_source["publication_year"] = "xmp"
        else:
            for pattern in _YEAR_CONTEXT_PATTERNS:
                m = pattern.search(first_two_pages)
                if m and _is_valid_year(int(m.group(1))):
                    publication_year = int(m.group(1))
                    metadata_source["publication_year"] = "first_page_regex"
                    break
        if publication_year is None:
            for date_key in ("creationDate", "modDate"):
                raw_date = str(info.get(date_key) or "")
                dm = _PDF_DATE_RE.search(raw_date)
                if dm and _is_valid_year(int(dm.group(1))):
                    publication_year = int(dm.group(1))
                    metadata_source["publication_year"] = "pdf_info"
                    break

        # Journal
        if "journal" in xmp and xmp["journal"]:
            journal = str(xmp["journal"]).strip()
            metadata_source["journal"] = "xmp"
        else:
            journal = NOT_REPORTED
            metadata_source["journal"] = "not_found"

        # Keywords
        raw_kw = (info.get("keywords") or "").strip()
        keywords = (
            [k.strip() for k in re.split(r"[;,]", raw_kw) if k.strip()]
            if raw_kw
            else []
        )

        pdf_producer = (info.get("producer") or "").strip() or NOT_REPORTED
        pdf_creator = (info.get("creator") or "").strip() or NOT_REPORTED

    meta = PaperMetadata(
        paper_id=paper_id,
        source_filename=pdf_path.name,
        source_path=str(pdf_path.resolve()),
        file_sha256=file_sha256,
        file_size_bytes=file_size,
        page_count=page_count,
        title=title,
        authors=authors,
        publication_year=publication_year,
        doi=doi,
        journal=journal,
        keywords=keywords,
        pdf_producer=pdf_producer,
        pdf_creator=pdf_creator,
        metadata_source=metadata_source,
    )
    return meta, page_texts, pages_without_text, warnings


def _bbox_center_inside(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _order_blocks_multicolumn(
    raw_blocks: list[dict[str, Any]],
    page_width: float,
) -> list[dict[str, Any]]:
    """Sort blocks into reading order with simple two-column layout detection."""
    if len(raw_blocks) < 4:
        return sorted(raw_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    mid_x = page_width / 2.0
    margin = page_width * 0.04
    left_col: list[dict[str, Any]] = []
    right_col: list[dict[str, Any]] = []
    spanning: list[dict[str, Any]] = []

    for blk in raw_blocks:
        x0, _, x1, _ = blk["bbox"]
        width = x1 - x0
        if width > page_width * 0.62 or (x0 < mid_x - margin and x1 > mid_x + margin):
            spanning.append(blk)
        elif x1 <= mid_x + margin:
            left_col.append(blk)
        elif x0 >= mid_x - margin:
            right_col.append(blk)
        else:
            spanning.append(blk)

    is_two_column = len(left_col) >= 2 and len(right_col) >= 2
    if not is_two_column:
        return sorted(raw_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    col_top_y = min(b["bbox"][1] for b in left_col + right_col)
    col_bottom_y = max(b["bbox"][3] for b in left_col + right_col)

    header_spans = sorted(
        [b for b in spanning if b["bbox"][3] <= col_top_y + 12],
        key=lambda b: (b["bbox"][1], b["bbox"][0]),
    )
    footer_spans = sorted(
        [b for b in spanning if b["bbox"][1] >= col_bottom_y - 12],
        key=lambda b: (b["bbox"][1], b["bbox"][0]),
    )
    mid_spans = sorted(
        [
            b
            for b in spanning
            if b not in header_spans and b not in footer_spans
        ],
        key=lambda b: (b["bbox"][1], b["bbox"][0]),
    )
    left_sorted = sorted(left_col, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    right_sorted = sorted(right_col, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    # Keep mid-page spanning items (e.g., wide tables/captions) grouped naturally before right column if top-half
    ordered: list[dict[str, Any]] = []
    ordered.extend(header_spans)
    if mid_spans:
        ordered.extend(mid_spans)
    ordered.extend(left_sorted)
    ordered.extend(right_sorted)
    ordered.extend(footer_spans)
    return ordered


def _extract_body_median_font_size(doc: pymupdf.Document) -> float:
    sizes: list[float] = []
    for page in doc:
        pdict = page.get_text("dict")
        for blk in pdict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    t = (span.get("text") or "").strip()
                    if t:
                        sz = float(span.get("size", 0.0))
                        if sz > 0:
                            # Weight briefly by word count capped at 10 to favor body prose
                            sizes.extend([sz] * min(len(t.split()), 10))
    return statistics.median(sizes) if sizes else 10.0


def _infer_heading_level(text: str, font_size: float, median_size: float, is_bold: bool) -> int | None:
    if len(text) > 140 or text.endswith(".") and not re.match(r"^\d+\.\s", text):
        return None
    if _TABLE_LABEL_RE.match(text) or _FIGURE_LABEL_RE.match(text):
        return None
    ratio = font_size / median_size if median_size > 0 else 1.0
    if ratio >= 1.45:
        return 1
    if ratio >= 1.2:
        return 2
    if is_bold and re.match(r"^\d+(?:\.\d+){0,2}\.?\s+[A-Z]", text):
        dots = text.split()[0].rstrip(".").count(".")
        return min(dots + 2, 4)
    if is_bold and len(text.split()) <= 8 and (
        re.match(
            r"^(?:abstract|introduction|results|discussion|experimental|methods|"
            r"materials and methods|conclusions?|acknowledgements?|references)\b",
            text,
            re.IGNORECASE,
        )
    ):
        return 2
    return None


def _parse_with_pymupdf_fallback(
    pdf_path: Path,
    paper_id: str,
) -> tuple[list[TextBlock], list[ExtractedTable], list[ExtractedFigure], str, list[str]]:
    """Multi-column-aware PyMuPDF fallback extraction including ``find_tables()``."""
    blocks: list[TextBlock] = []
    tables: list[ExtractedTable] = []
    figures: list[ExtractedFigure] = []
    md_parts: list[str] = []
    warnings: list[str] = []

    section_stack: list[tuple[int, str]] = []
    reading_order = 0
    block_counter = 0
    table_counter = 0
    figure_counter = 0

    with pymupdf.open(pdf_path) as doc:
        median_font = _extract_body_median_font_size(doc)

        for page_idx in range(doc.page_count):
            page = doc[page_idx]
            page_num = page_idx + 1
            if is_publisher_cover_page(page.get_text("text") or "", page_idx, doc.page_count):
                continue
            page_width = float(page.rect.width) or 612.0

            # 1. Detect tables via PyMuPDF
            page_table_bboxes: list[tuple[float, float, float, float]] = []
            page_tables: list[dict[str, Any]] = []
            if hasattr(page, "find_tables"):
                try:
                    tf = page.find_tables()
                    for t_obj in getattr(tf, "tables", []):
                        raw_grid = t_obj.extract() or []
                        cleaned_grid = [
                            ["" if cell is None else str(cell).strip() for cell in row]
                            for row in raw_grid
                        ]
                        # Drop fully empty rows
                        cleaned_grid = [r for r in cleaned_grid if any(c for c in r)]
                        if len(cleaned_grid) < 2:
                            continue
                        t_bbox = tuple(float(v) for v in t_obj.bbox)
                        page_table_bboxes.append(t_bbox)
                        page_tables.append(
                            {
                                "bbox": t_bbox,
                                "headers": cleaned_grid[0],
                                "rows": cleaned_grid[1:],
                                "caption": NOT_REPORTED,
                                "label": NOT_REPORTED,
                                "footnotes": [],
                            }
                        )
                except Exception as exc:
                    warnings.append(f"PyMuPDF table detection failed on page {page_num}: {exc}")

            # 2. Extract text blocks excluding cells inside detected table bboxes
            pdict = page.get_text("dict")
            raw_text_blocks: list[dict[str, Any]] = []
            for blk in pdict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                bbox = tuple(float(v) for v in blk.get("bbox", (0, 0, 0, 0)))
                if any(_bbox_center_inside(bbox, tb) for tb in page_table_bboxes):
                    continue
                lines_out: list[str] = []
                sizes: list[float] = []
                bold_chars = 0
                total_chars = 0
                for line in blk.get("lines", []):
                    spans_text = []
                    for span in line.get("spans", []):
                        st = span.get("text", "")
                        if st:
                            spans_text.append(st)
                            if st.strip():
                                sizes.append(float(span.get("size", 0.0)))
                                total_chars += len(st.strip())
                                flags = int(span.get("flags", 0))
                                font_name = str(span.get("font", "")).lower()
                                if (flags & 16) or "bold" in font_name:
                                    bold_chars += len(st.strip())
                    line_str = "".join(spans_text).strip()
                    if line_str:
                        lines_out.append(line_str)
                text = "\n".join(lines_out).strip()
                if not text:
                    continue
                raw_text_blocks.append(
                    {
                        "bbox": bbox,
                        "text": text,
                        "font_size": statistics.median(sizes) if sizes else median_font,
                        "is_bold": (bold_chars / total_chars >= 0.7) if total_chars else False,
                    }
                )

            ordered_blocks = _order_blocks_multicolumn(raw_text_blocks, page_width)

            # 3. Associate table captions & immediate footnotes on the same page
            consumed_indices: set[int] = set()
            for t_entry in page_tables:
                tx0, ty0, tx1, ty1 = t_entry["bbox"]
                best_cap_idx: int | None = None
                best_cap_dist = float("inf")
                for idx, blk in enumerate(ordered_blocks):
                    if idx in consumed_indices:
                        continue
                    flat = re.sub(r"\s+", " ", blk["text"]).strip()
                    if _TABLE_LABEL_RE.match(flat):
                        _, by0, _, by1 = blk["bbox"]
                        # Prefer caption immediately above the table
                        dist = abs(ty0 - by1) if by1 <= ty0 + 18 else abs(by0 - ty1) + 120
                        if dist < best_cap_dist and dist < 240:
                            best_cap_dist = dist
                            best_cap_idx = idx
                if best_cap_idx is not None:
                    cap_text = re.sub(r"\s+", " ", ordered_blocks[best_cap_idx]["text"]).strip()
                    t_entry["caption"] = cap_text
                    t_entry["label"] = _extract_label(cap_text, _TABLE_LABEL_RE)
                    consumed_indices.add(best_cap_idx)

                # Attach immediate short footnote blocks directly below table
                for idx, blk in enumerate(ordered_blocks):
                    if idx in consumed_indices:
                        continue
                    bx0, by0, bx1, _ = blk["bbox"]
                    flat = re.sub(r"\s+", " ", blk["text"]).strip()
                    if (
                        ty1 - 4 <= by0 <= ty1 + 95
                        and bx0 <= tx1 + 20
                        and bx1 >= tx0 - 20
                        and len(flat) <= 600
                        and blk["font_size"] <= median_font + 0.5
                        and _TABLE_FOOTNOTE_START_RE.match(flat)
                    ):
                        t_entry["footnotes"].append(flat)
                        consumed_indices.add(idx)

            # 4. Merge text blocks and tables in rough vertical reading order
            emitted_tables: set[int] = set()
            in_references = False

            for idx, blk in enumerate(ordered_blocks):
                if idx in consumed_indices:
                    continue
                bx0, by0, bx1, by1 = blk["bbox"]

                # Emit any table whose top sits above this block
                for t_idx, t_entry in enumerate(page_tables):
                    if t_idx in emitted_tables:
                        continue
                    if t_entry["bbox"][1] <= by0:
                        table_counter += 1
                        table_id = f"{paper_id}_tbl{table_counter:02d}"
                        md_tbl = _grid_to_markdown(t_entry["headers"], t_entry["rows"])
                        tx0, ty0, tx1, ty1 = t_entry["bbox"]
                        ext_table = ExtractedTable(
                            table_id=table_id,
                            paper_id=paper_id,
                            label=t_entry["label"],
                            caption=t_entry["caption"],
                            footnotes=t_entry["footnotes"],
                            page_number=page_num,
                            reading_order=reading_order,
                            section_path=[title for _, title in section_stack],
                            markdown=md_tbl,
                            headers=t_entry["headers"],
                            rows=t_entry["rows"],
                            bbox=BoundingBox(
                                x0=tx0, y0=ty0, x1=tx1, y1=ty1,
                                page_number=page_num, coord_origin="TOPLEFT",
                            ),
                            source_backend="pymupdf_fallback",
                        )
                        tables.append(ext_table)
                        reading_order += 1
                        if ext_table.caption != NOT_REPORTED:
                            md_parts.append(f"**{ext_table.caption}**")
                        md_parts.append(md_tbl)
                        for fn in ext_table.footnotes:
                            md_parts.append(f"*{fn}*")
                        emitted_tables.add(t_idx)

                flat_text = re.sub(r"\s+", " ", blk["text"]).strip()
                heading_level = _infer_heading_level(
                    flat_text, blk["font_size"], median_font, blk["is_bold"]
                )
                block_type: BlockType = "paragraph"
                if heading_level is not None:
                    block_type = "heading"
                    section_path = _update_section_path(section_stack, heading_level, flat_text)
                    in_references = bool(_REF_HEADER_RE.match(flat_text))
                    md_parts.append(f"{'#' * heading_level} {flat_text}")
                elif _FIGURE_LABEL_RE.match(flat_text):
                    block_type = "caption"
                    section_path = [title for _, title in section_stack]
                    figure_counter += 1
                    figures.append(
                        ExtractedFigure(
                            figure_id=f"{paper_id}_fig{figure_counter:02d}",
                            paper_id=paper_id,
                            label=_extract_label(flat_text, _FIGURE_LABEL_RE),
                            caption=flat_text,
                            page_number=page_num,
                            reading_order=reading_order,
                            section_path=section_path,
                            bbox=BoundingBox(
                                x0=bx0, y0=by0, x1=bx1, y1=by1,
                                page_number=page_num, coord_origin="TOPLEFT",
                            ),
                            source_backend="pymupdf_fallback",
                        )
                    )
                    md_parts.append(f"*{flat_text}*")
                elif _TABLE_LABEL_RE.match(flat_text):
                    block_type = "caption"
                    section_path = [title for _, title in section_stack]
                    md_parts.append(f"**{flat_text}**")
                elif in_references:
                    block_type = "reference"
                    section_path = [title for _, title in section_stack]
                    md_parts.append(blk["text"])
                else:
                    section_path = [title for _, title in section_stack]
                    md_parts.append(blk["text"])

                block_counter += 1
                blocks.append(
                    TextBlock(
                        element_id=f"{paper_id}_p{page_num:02d}_blk{block_counter:04d}",
                        paper_id=paper_id,
                        block_type=block_type,
                        reading_order=reading_order,
                        page_number=page_num,
                        section_path=section_path,
                        heading_level=heading_level,
                        text=blk["text"],
                        bbox=BoundingBox(
                            x0=bx0, y0=by0, x1=bx1, y1=by1,
                            page_number=page_num, coord_origin="TOPLEFT",
                        ),
                        source_backend="pymupdf_fallback",
                    )
                )
                reading_order += 1

            # Emit any remaining tables on this page
            for t_idx, t_entry in enumerate(page_tables):
                if t_idx in emitted_tables:
                    continue
                table_counter += 1
                table_id = f"{paper_id}_tbl{table_counter:02d}"
                md_tbl = _grid_to_markdown(t_entry["headers"], t_entry["rows"])
                tx0, ty0, tx1, ty1 = t_entry["bbox"]
                ext_table = ExtractedTable(
                    table_id=table_id,
                    paper_id=paper_id,
                    label=t_entry["label"],
                    caption=t_entry["caption"],
                    footnotes=t_entry["footnotes"],
                    page_number=page_num,
                    reading_order=reading_order,
                    section_path=[title for _, title in section_stack],
                    markdown=md_tbl,
                    headers=t_entry["headers"],
                    rows=t_entry["rows"],
                    bbox=BoundingBox(
                        x0=tx0, y0=ty0, x1=tx1, y1=ty1,
                        page_number=page_num, coord_origin="TOPLEFT",
                    ),
                    source_backend="pymupdf_fallback",
                )
                tables.append(ext_table)
                reading_order += 1
                if ext_table.caption != NOT_REPORTED:
                    md_parts.append(f"**{ext_table.caption}**")
                md_parts.append(md_tbl)
                for fn in ext_table.footnotes:
                    md_parts.append(f"*{fn}*")

    full_markdown = "\n\n".join(md_parts).strip()
    return blocks, tables, figures, full_markdown, warnings


# ---------------------------------------------------------------------------
# Primary parser class: IBM Docling + PyMuPDF
# ---------------------------------------------------------------------------
class ScientificPDFParser:
    """Reusable scientific PDF parser caching the Docling converter across batches."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._docling_converter: Any = None
        self._docling_init_error: str | None = None

    def _get_docling_converter(self) -> Any:
        if self._docling_converter is not None:
            return self._docling_converter
        if self._docling_init_error is not None:
            raise RuntimeError(self._docling_init_error)

        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as exc:
            self._docling_init_error = f"IBM Docling is not installed: {exc}"
            raise RuntimeError(self._docling_init_error) from exc

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = self.settings.docling_do_ocr
        pipeline_options.do_table_structure = self.settings.docling_do_table_structure

        if self.settings.docling_do_table_structure and hasattr(
            pipeline_options, "table_structure_options"
        ):
            tso = pipeline_options.table_structure_options
            if hasattr(tso, "do_cell_matching"):
                tso.do_cell_matching = True
            try:
                from docling.datamodel.pipeline_options import TableFormerMode

                if hasattr(tso, "mode"):
                    tso.mode = TableFormerMode.ACCURATE
            except ImportError:
                pass

        # Thread/device configuration guarded across Docling v2 releases
        try:
            from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions

            pipeline_options.accelerator_options = AcceleratorOptions(
                num_threads=self.settings.docling_num_threads,
                device=AcceleratorDevice.AUTO,
            )
        except (ImportError, AttributeError):
            pass

        self._docling_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        return self._docling_converter

    def _parse_with_docling(
        self,
        pdf_path: Path,
        paper_id: str,
    ) -> tuple[list[TextBlock], list[ExtractedTable], list[ExtractedFigure], str, list[str]]:
        converter = self._get_docling_converter()
        conv_result = converter.convert(str(pdf_path))
        docling_doc = conv_result.document

        from docling_core.types.doc import PictureItem, TableItem

        warnings: list[str] = []
        blocks: list[TextBlock] = []
        tables: list[ExtractedTable] = []
        figures: list[ExtractedFigure] = []

        # Collect caption/footnote self_refs attached directly to tables/pictures
        attached_refs: set[str] = set()
        for item, _ in docling_doc.iterate_items():
            if isinstance(item, (TableItem, PictureItem)):
                attached_refs.update(_collect_docling_ref_ids(item))

        section_stack: list[tuple[int, str]] = []
        reading_order = 0
        block_counter = 0
        table_counter = 0
        figure_counter = 0

        for item, tree_level in docling_doc.iterate_items():
            prov_list = getattr(item, "prov", None) or []
            page_num = 1
            bbox: BoundingBox | None = None
            if prov_list:
                raw_page = getattr(prov_list[0], "page_no", 1)
                try:
                    page_num = max(1, int(raw_page))
                except (TypeError, ValueError):
                    page_num = 1
                bbox = _extract_docling_bbox(prov_list[0], page_num)

            current_section = [title for _, title in section_stack]

            if isinstance(item, TableItem):
                table_counter += 1
                markdown = ""
                try:
                    markdown = item.export_to_markdown(doc=docling_doc)
                except TypeError:
                    markdown = item.export_to_markdown()
                headers, rows = _table_data_from_docling_item(item, markdown)
                if not markdown.strip() and (headers or rows):
                    markdown = _grid_to_markdown(headers, rows)
                caption = _extract_docling_caption(item, docling_doc)
                label = _extract_label(caption, _TABLE_LABEL_RE)
                footnotes = _resolve_docling_ref_texts(
                    docling_doc, getattr(item, "footnotes", None)
                )
                tables.append(
                    ExtractedTable(
                        table_id=f"{paper_id}_tbl{table_counter:02d}",
                        paper_id=paper_id,
                        label=label,
                        caption=caption,
                        footnotes=footnotes,
                        page_number=page_num,
                        reading_order=reading_order,
                        section_path=current_section,
                        markdown=markdown,
                        headers=headers,
                        rows=rows,
                        bbox=bbox,
                        source_backend="docling",
                    )
                )
                reading_order += 1
                continue

            if isinstance(item, PictureItem):
                figure_counter += 1
                caption = _extract_docling_caption(item, docling_doc)
                label = _extract_label(caption, _FIGURE_LABEL_RE)
                figures.append(
                    ExtractedFigure(
                        figure_id=f"{paper_id}_fig{figure_counter:02d}",
                        paper_id=paper_id,
                        label=label,
                        caption=caption,
                        page_number=page_num,
                        reading_order=reading_order,
                        section_path=current_section,
                        bbox=bbox,
                        source_backend="docling",
                    )
                )
                reading_order += 1
                continue

            self_ref = getattr(item, "self_ref", None)
            if isinstance(self_ref, str) and self_ref in attached_refs:
                continue

            text = getattr(item, "text", None)
            if not text or not str(text).strip():
                continue
            text_str = str(text)

            label_obj = getattr(item, "label", "")
            label_val = str(getattr(label_obj, "value", label_obj)).lower()
            block_type: BlockType
            heading_level: int | None = None

            if label_val == "title":
                block_type = "heading"
                heading_level = 1
                current_section = _update_section_path(section_stack, heading_level, text_str)
            elif label_val == "section_header":
                block_type = "heading"
                raw_level = getattr(item, "level", None)
                if isinstance(raw_level, int) and 1 <= raw_level <= 6:
                    heading_level = raw_level
                else:
                    heading_level = min(max(int(tree_level) + 1, 2), 6)
                current_section = _update_section_path(section_stack, heading_level, text_str)
            elif label_val == "list_item":
                block_type = "list_item"
            elif label_val == "formula":
                block_type = "equation"
            elif label_val == "footnote":
                block_type = "footnote"
            elif label_val == "caption":
                block_type = "caption"
            elif label_val == "reference":
                block_type = "reference"
            elif label_val == "page_header":
                block_type = "page_header"
            elif label_val == "page_footer":
                block_type = "page_footer"
            elif label_val in {"text", "paragraph"}:
                block_type = "paragraph"
            else:
                block_type = "other"

            block_counter += 1
            blocks.append(
                TextBlock(
                    element_id=f"{paper_id}_p{page_num:02d}_blk{block_counter:04d}",
                    paper_id=paper_id,
                    block_type=block_type,
                    reading_order=reading_order,
                    page_number=page_num,
                    section_path=current_section,
                    heading_level=heading_level,
                    text=text_str,
                    bbox=bbox,
                    source_backend="docling",
                )
            )
            reading_order += 1

        full_markdown = docling_doc.export_to_markdown()
        return blocks, tables, figures, full_markdown, warnings

    def parse(
        self,
        pdf_path: Path,
        backend: Literal["auto", "docling", "pymupdf"] = "auto",
    ) -> ParsedDocument:
        """Parse a single scientific PDF into a validated ``ParsedDocument``."""
        pdf_path = pdf_path.resolve()
        if not pdf_path.exists() or not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        start_time = time.perf_counter()
        sha256 = compute_file_sha256(pdf_path)
        paper_id = generate_paper_id(pdf_path, sha256)

        metadata, page_texts, pages_without_text, warnings = extract_metadata_pymupdf(
            pdf_path=pdf_path,
            paper_id=paper_id,
            file_sha256=sha256,
        )

        likely_scanned = (
            metadata.page_count > 0
            and (len(pages_without_text) / metadata.page_count) >= 0.5
        )
        if likely_scanned:
            warnings.append(
                f"{len(pages_without_text)}/{metadata.page_count} pages have <{_MIN_PAGE_TEXT_CHARS} "
                "extractable characters; likely scanned PDF (OCR is locked to do_ocr=False)."
            )

        chosen_backend: ParserBackend
        fallback_reason: str | None = None
        blocks: list[TextBlock]
        tables: list[ExtractedTable]
        figures: list[ExtractedFigure]
        full_markdown: str
        parse_warnings: list[str]

        if backend == "pymupdf":
            chosen_backend = "pymupdf_fallback"
            fallback_reason = "Explicitly requested --backend pymupdf."
            blocks, tables, figures, full_markdown, parse_warnings = (
                _parse_with_pymupdf_fallback(pdf_path, paper_id)
            )
        else:
            try:
                chosen_backend = "docling"
                blocks, tables, figures, full_markdown, parse_warnings = (
                    self._parse_with_docling(pdf_path, paper_id)
                )
            except Exception as exc:
                if backend == "docling" or not self.settings.docling_fallback_on_error:
                    raise
                fallback_reason = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Docling failed on %s (%s); falling back to PyMuPDF.",
                    pdf_path.name,
                    fallback_reason,
                )
                warnings.append(f"Docling failed; used PyMuPDF fallback: {fallback_reason}")
                chosen_backend = "pymupdf_fallback"
                blocks, tables, figures, full_markdown, parse_warnings = (
                    _parse_with_pymupdf_fallback(pdf_path, paper_id)
                )

        warnings.extend(parse_warnings)

        # Backfill title from first heading if PyMuPDF metadata/layout missed it
        if metadata.title == NOT_REPORTED:
            for blk in blocks:
                if blk.block_type == "heading" and blk.page_number == 1 and len(blk.text.strip()) >= 12:
                    metadata.title = re.sub(r"\s+", " ", blk.text).strip()
                    metadata.metadata_source["title"] = f"{chosen_backend}_first_heading"
                    break

        duration = round(time.perf_counter() - start_time, 3)
        quality = ParseQualityMetrics(
            total_text_chars=sum(len(b.text) for b in blocks),
            total_blocks=len(blocks),
            total_tables=len(tables),
            total_figures=len(figures),
            total_headings=sum(1 for b in blocks if b.block_type == "heading"),
            tables_with_captions=sum(1 for t in tables if t.caption != NOT_REPORTED),
            tables_with_footnotes=sum(1 for t in tables if len(t.footnotes) > 0),
            figures_with_captions=sum(1 for f in figures if f.caption != NOT_REPORTED),
            pages_without_text=pages_without_text,
            likely_scanned_pdf=likely_scanned,
            has_doi=metadata.doi != NOT_REPORTED,
            has_year=metadata.publication_year is not None,
            parse_duration_seconds=duration,
        )

        parser_versions = {
            "pymupdf": _get_package_version("PyMuPDF"),
            "docling": _get_package_version("docling"),
        }

        return ParsedDocument(
            ingested_at_utc=datetime.now(timezone.utc),
            parser_backend=chosen_backend,
            parser_versions=parser_versions,
            fallback_reason=fallback_reason,
            warnings=warnings,
            metadata=metadata,
            full_markdown=full_markdown,
            blocks=blocks,
            tables=tables,
            figures=figures,
            page_texts=page_texts,
            quality=quality,
        )


def render_document_markdown(doc: ParsedDocument) -> str:
    """Render a human-inspectable Markdown snapshot preserving metadata and table provenance."""
    meta = doc.metadata
    authors_str = "; ".join(meta.authors) if meta.authors else NOT_REPORTED
    year_str = str(meta.publication_year) if meta.publication_year is not None else NOT_REPORTED
    lines = [
        "---",
        f"paper_id: {meta.paper_id}",
        f"title: {meta.title}",
        f"authors: {authors_str}",
        f"publication_year: {year_str}",
        f"doi: {meta.doi}",
        f"journal: {meta.journal}",
        f"source_filename: {meta.source_filename}",
        f"page_count: {meta.page_count}",
        f"parser_backend: {doc.parser_backend}",
    ]
    if doc.fallback_reason:
        lines.append(f"fallback_reason: {doc.fallback_reason}")
    lines.extend(["---", "", doc.full_markdown.strip(), ""])

    if doc.tables:
        lines.append("## Extracted Tables (Structured Appendix)")
        lines.append("")
        for tbl in doc.tables:
            lines.append(f"### {tbl.table_id} | {tbl.label} (Page {tbl.page_number})")
            lines.append(f"- **Caption:** {tbl.caption}")
            if tbl.section_path:
                lines.append(f"- **Section:** {' > '.join(tbl.section_path)}")
            lines.append(f"- **Shape:** {tbl.num_rows} data rows x {tbl.num_cols} columns")
            lines.append("")
            lines.append(tbl.markdown)
            if tbl.footnotes:
                lines.append("")
                lines.append("**Footnotes:**")
                for fn in tbl.footnotes:
                    lines.append(f"- {fn}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
