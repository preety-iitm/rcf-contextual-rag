"""Module 2: Scientific text preprocessing, canonical section classification,
table/figure/caption/footnote linking, and provenance-tracked chunking.

Standalone CLI usage:
    python -m src.preprocessing.chunker --input data/parsed --output-dir data/chunks
    python -m src.preprocessing.chunker --input data/parsed/<paper_id>.json --output-dir data/chunks
"""

from __future__ import annotations

import argparse
import html
import logging
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from src.config import get_settings
from src.schemas.chunk import (
    CanonicalSection,
    ChunkingConfig,
    ChunkingRunFileResult,
    ChunkingRunSummary,
    ChunkingStats,
    ChunkType,
    LinkedFigure,
    LinkedTable,
    PreprocessedBlock,
    PreprocessedDocument,
    TrackedChunk,
)
from src.schemas.document import NOT_REPORTED, ExtractedTable, ParsedDocument, TextBlock

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns tailored for biomass / lignin / catalysis papers
# ---------------------------------------------------------------------------
_NUMBERED_HEADING_RE = re.compile(r"^(?:section\s+)?(S?\d+(?:\.\d+)*)\.?(?:\s|$)", re.IGNORECASE)
_ROMAN_HEADING_RE = re.compile(r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X)\.\s+\S")
_INLINE_ABSTRACT_RE = re.compile(
    r"^(?:abstract|summary|graphical\s+abstract)\s*[:\-–—.]?\s+\S", re.IGNORECASE
)
_TABLE_CAPTION_STRICT_RE = re.compile(
    r"^\s*(Table\s+[A-Z]?\d+(?:\.\d+)?)\s*[.:]\s*\S", re.IGNORECASE
)
_FIGURE_CAPTION_STRICT_RE = re.compile(
    r"^\s*((?:Figure|Fig\.?|Scheme|Chart)\s+[A-Z]?\d+(?:\.\d+)?)\s*[.:]\s*\S",
    re.IGNORECASE,
)
_TABLE_LABEL_LOOSE_RE = re.compile(
    r"^\s*(Table\s+[A-Z]?\d+(?:\.\d+)?)\b", re.IGNORECASE
)
_FIGURE_LABEL_LOOSE_RE = re.compile(
    r"^\s*((?:Figure|Fig\.?|Scheme|Chart)\s+[A-Z]?\d+(?:\.\d+)?)\b", re.IGNORECASE
)
_TABLE_FOOTNOTE_RE = re.compile(
    r"^\s*(?:\[[a-z0-9]\]\s+|[a-z]\s+|[a-z]\)|[a-z]\.|[\*\†\‡\§]+|notes?\s*:|"
    r"reaction\s+conditions?\s*:|conditions?\s*:|n\.?d\.?\s*[:=]|"
    r"b\.?d\.?l\.?\s*[:=]|wt%\s+(?:on|based\s+on)|yields?\s+(?:are|were|reported))",
    re.IGNORECASE,
)
_YIELD_BASIS_CUE_RE = re.compile(
    r"(?:wt\s*%|mol\s*%|mass\s*%|c-?mol\s*%|klason|dry\s+biomass|original\s+lignin|"
    r"basis|\bkl\b|carbon\s+yield|selectivity|delignification)",
    re.IGNORECASE,
)
_DEHYPHEN_RE = re.compile(r"\b([A-Za-z]{3,})-\s*\n\s*([a-z]{2,})\b")
_CHEM_HYPHEN_PREFIXES = frozenset(
    {
        "alpha", "beta", "gamma", "delta", "ortho", "meta", "para", "cis", "trans",
        "non", "pre", "post", "sub", "anti", "hemi", "semi", "multi", "self",
        "cross", "co", "re",
    }
)
_SENTENCE_ABBREVS = (
    "Fig.", "Figs.", "Eq.", "Eqs.", "Ref.", "Refs.", "Tab.", "vs.", "etc.",
    "e.g.", "i.e.", "et al.", "wt.", "vol.", "ca.", "approx.", "No.", "Dr.",
    "Prof.", "St.", "resp.", "min.", "max.", "cf.", "Sec.", "Ch.",
)
_TABLE_REF_BLOCK_RE = re.compile(
    r"\bTables?\s+([A-Z]?\d+(?:\.\d+)?(?:\s*(?:[-–—]|and|,|&)\s*[A-Z]?\d+(?:\.\d+)?)*)",
    re.IGNORECASE,
)
_FIGURE_REF_BLOCK_RE = re.compile(
    r"\b(Figures?|Figs?\.?|Schemes?|Charts?)\s+"
    r"([A-Z]?\d+(?:\.\d+)?[a-z]?(?:\s*(?:[-–—]|and|,|&)\s*[A-Z]?\d+(?:\.\d+)?[a-z]?)*)",
    re.IGNORECASE,
)

# Strict top-level container section patterns (safe against paper titles like
# "Reductive Catalytic Fractionation of Birch Sawdust over Supported Catalysts").
_STRICT_SECTION_RULES: tuple[tuple[CanonicalSection, re.Pattern[str]], ...] = (
    (
        "References",
        re.compile(
            r"^(?:(?:notes?\s+(?:and|&)\s+)?references|bibliography|literature\s+cited|works\s+cited)$",
            re.IGNORECASE,
        ),
    ),
    (
        "Acknowledgements",
        re.compile(
            r"^(?:acknowledgements?|acknowledgments?|funding|author\s+contributions?|"
            r"author\s+information|authors?|orcid|corresponding\s+authors?|notes?|"
            r"conflicts?\s+of\s+interest|competing\s+interests?|declarations?|"
            r"data\s+availability)$",
            re.IGNORECASE,
        ),
    ),
    (
        "Supporting Information",
        re.compile(
            r"^(?:supporting\s+information|associated\s+content|supplementary\s+"
            r"(?:information|materials?|data|notes?|tables?|figures?)|"
            r"electronic\s+supplementary(?:\s+information)?)$",
            re.IGNORECASE,
        ),
    ),
    (
        "Abstract",
        re.compile(r"^(?:abstract|synopsis|graphical\s+abstract)$", re.IGNORECASE),
    ),
    (
        "Conclusions",
        re.compile(
            r"^(?:conclusions?|concluding\s+remarks|summary\s+and\s+conclusions?|"
            r"conclusions?\s+and\s+(?:outlook|perspectives?|future\s+work)|outlook)$",
            re.IGNORECASE,
        ),
    ),
    (
        "Results & Discussion",
        re.compile(
            r"^(?:results?\s*(?:and|&)\s*discussions?|results?|discussions?)$",
            re.IGNORECASE,
        ),
    ),
    (
        "Experimental Methods",
        re.compile(
            r"^(?:experimental(?:\s+(?:section|methods?|procedures?|details?))?|"
            r"materials?\s*(?:and|&)\s*methods?|methods?|methodology|"
            r"experimental\s+and\s+analytical\s+methods?)$",
            re.IGNORECASE,
        ),
    ),
    (
        "Introduction",
        re.compile(r"^(?:introduction|background|overview)$", re.IGNORECASE),
    ),
)

# Secondary subsection-level cues (checked ONLY on subsections or short numbered
# headings when no top-level container section matched).
_SUBSECTION_DOMAIN_RULES: tuple[tuple[CanonicalSection, re.Pattern[str]], ...] = (
    (
        "Results & Discussion",
        re.compile(
            r"\b(?:catalyst\s+screening|effect\s+of|influence\s+of|product\s+distribution|"
            r"monomer\s+yields?|mass\s+balance|delignification|recyclability|"
            r"catalyst\s+stability|reaction\s+mechanism|reaction\s+pathways?|"
            r"techno-?economic|life\s+cycle)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Experimental Methods",
        re.compile(
            r"\b(?:biomass\s+(?:preparation|characterization|feedstock)|feedstock|"
            r"catalyst\s+(?:preparation|synthesis|characterization)|"
            r"characterization|reductive\s+catalytic\s+fractionation|rcf\s+procedure|"
            r"catalytic\s+(?:tests?|reactions?|activity\s+tests?)|reaction\s+procedure|"
            r"product\s+analysis|analytical\s+(?:methods?|procedures?)|"
            r"pretreatment\s+procedure|fractionation\s+procedure)\b",
            re.IGNORECASE,
        ),
    ),
)

_MAJOR_UNNUMBERED_HEADINGS_RE = re.compile(
    r"^(?:abstract|introduction|background|experimental(?:\s+(?:section|methods?|procedures?))?|"
    r"materials?\s+and\s+methods?|methods?|results?(?:\s*(?:and|&)\s*discussions?)?|"
    r"discussion|conclusions?|concluding\s+remarks|acknowledgements?|acknowledgments?|"
    r"supporting\s+information|supplementary\s+information|references|bibliography|"
    r"literature\s+cited|funding|author\s+contributions?)$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Low-level text, token, and reference helpers
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimate (no external tokenizer required)."""
    if not text or not text.strip():
        return 0
    words = len(text.split())
    char_est = math.ceil(len(text) / 4.0)
    return max(words, int(math.ceil(words * 1.25)), char_est)


def clean_scientific_text(raw: str) -> tuple[str, list[str]]:
    """Clean extraction artifacts without altering formulas, units, decimals, or signs."""
    if not raw:
        return "", []
    text = raw
    transforms: list[str] = []

    unescaped = html.unescape(text)
    if unescaped != text:
        text = unescaped
        transforms.append("html_unescape")

    stripped_zw = re.sub(r"[\u00ad\u200b\u200c\u200d\ufeff]", "", text)
    if stripped_zw != text:
        text = stripped_zw
        transforms.append("strip_invisible_chars")

    # Wiley ChemSusChem encodes "±" between numbers as \x06 or replacement char \ufffd
    fixed_pm = re.sub(r"(\d)\s*[\x06\ufffd]\s*(\d)", r"\1 ± \2", text)
    if fixed_pm != text:
        text = fixed_pm
        transforms.append("wiley_pm_glyph_fix")

    def _safe_dehyphen(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        if left.lower() in _CHEM_HYPHEN_PREFIXES:
            return f"{left}-{right}"
        return f"{left}{right}"

    dehyph = _DEHYPHEN_RE.sub(_safe_dehyphen, text)
    if dehyph != text:
        text = dehyph
        transforms.append("dehyphenate_line_break")

    norm_spaces = re.sub(r"[\u00a0\u2002\u2003\u2009\u202f]+", " ", text)
    # Collapse horizontal spaces per line while preserving blank paragraph breaks
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in norm_spaces.splitlines()]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    if joined != text:
        text = joined
        transforms.append("whitespace_norm")

    return text, transforms


def split_scientific_sentences(text: str) -> list[str]:
    """Split prose into sentences while protecting scientific abbreviations and decimals."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    sentinel = "\x00"
    masked = cleaned
    for abbr in _SENTENCE_ABBREVS:
        pattern = re.compile(re.escape(abbr), re.IGNORECASE)
        masked = pattern.sub(lambda m: m.group(0).replace(".", sentinel), masked)

    # Protect single-letter initials like "A. Researcher" and "wt. %"
    masked = re.sub(r"\b([A-Z])\.\s+(?=[A-Z])", rf"\1{sentinel} ", masked)

    # Split only on terminal punctuation followed by whitespace + uppercase/digit/open-paren/quote
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“])", masked)
    sentences = [p.replace(sentinel, ".").strip() for p in parts if p.strip()]
    return sentences


def _normalize_label(prefix: str, token: str) -> str:
    p = prefix.strip().rstrip(".").lower()
    if p.startswith("fig"):
        canon_prefix = "Figure"
    elif p.startswith("tab"):
        canon_prefix = "Table"
    elif p.startswith("scheme"):
        canon_prefix = "Scheme"
    elif p.startswith("chart"):
        canon_prefix = "Chart"
    else:
        canon_prefix = prefix.strip().title()
    return f"{canon_prefix} {token.strip()}"


def _expand_ref_tokens(raw_span: str) -> list[str]:
    """Expand lists/ranges like '1 and 2', '1–3', or 'S1, S2' into individual tokens."""
    out: list[str] = []
    # Split on commas / 'and' / '&'
    segments = re.split(r"\s*(?:,|and|&)\s*", raw_span.strip(), flags=re.IGNORECASE)
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        rm = re.match(r"^([A-Z]?)(\d+)\s*[-–—]\s*\1?(\d+)$", seg, re.IGNORECASE)
        if rm:
            prefix, start_s, end_s = rm.group(1), rm.group(2), rm.group(3)
            start_n, end_n = int(start_s), int(end_s)
            if 0 <= end_n - start_n <= 20:
                for n in range(start_n, end_n + 1):
                    out.append(f"{prefix}{n}")
                continue
        out.append(seg)
    return out


def extract_table_and_figure_refs(text: str) -> tuple[list[str], list[str]]:
    """Return deduplicated normalized ``(table_refs, figure_refs)`` mentioned in ``text``."""
    table_refs: list[str] = []
    seen_t: set[str] = set()
    for match in _TABLE_REF_BLOCK_RE.finditer(text):
        for tok in _expand_ref_tokens(match.group(1)):
            lbl = _normalize_label("Table", tok)
            if lbl not in seen_t:
                seen_t.add(lbl)
                table_refs.append(lbl)

    figure_refs: list[str] = []
    seen_f: set[str] = set()
    for match in _FIGURE_REF_BLOCK_RE.finditer(text):
        prefix = match.group(1)
        for tok in _expand_ref_tokens(match.group(2)):
            # Strip trailing sub-panel letters ('1a' -> '1') for canonical figure linking
            base_tok = re.sub(r"([0-9])[a-z]$", r"\1", tok, flags=re.IGNORECASE)
            lbl = _normalize_label(prefix, base_tok)
            if lbl not in seen_f:
                seen_f.add(lbl)
                figure_refs.append(lbl)

    return table_refs, figure_refs


def _infer_heading_depth(text: str, raw_level: int | None) -> int:
    """Reconstruct nested heading depth from numeric prefixes (fixes flat Docling levels)."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    num_match = _NUMBERED_HEADING_RE.match(cleaned)
    if num_match:
        token = num_match.group(1).strip(".")
        depth = token.count(".") + 1
        return min(max(depth, 1), 4)
    if _ROMAN_HEADING_RE.match(cleaned):
        return 1
    if _MAJOR_UNNUMBERED_HEADINGS_RE.match(cleaned):
        return 1
    if raw_level is not None and 1 <= raw_level <= 4:
        return raw_level
    return 1


def _strip_heading_prefix(heading: str) -> str:
    cleaned = heading.strip()
    # Strip publisher bullets/badges (e.g., ACS "■ ", "*S ", "● ", "▪ ")
    cleaned = re.sub(r"^(?:[\u25a0-\u25ff\u2022\u2023\u25e6\u2043\u2219■▪●•◆◇▶►★☆]+\s*)+", "", cleaned)
    cleaned = re.sub(r"^\*S\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"^(?:section\s+)?(?:S?\d+(?:\.\d+)*(?:\.\s*|\s+)|[IVX]+(?:\.\s*|\s+))",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip() or heading.strip()


def _match_strict_heading(heading: str) -> CanonicalSection | None:
    cleaned = _strip_heading_prefix(heading)
    if len(cleaned) > 70:
        return None
    for section_name, pattern in _STRICT_SECTION_RULES:
        if pattern.match(cleaned):
            return section_name
    return None


def _match_domain_subsection(heading: str) -> CanonicalSection | None:
    # Reject unnumbered paper titles; allow only numbered subsections or short headings
    has_num_prefix = bool(_NUMBERED_HEADING_RE.match(heading.strip()))
    cleaned = _strip_heading_prefix(heading)
    if len(cleaned) > 75:
        return None
    if not has_num_prefix and len(cleaned.split()) > 6:
        return None
    for section_name, pattern in _SUBSECTION_DOMAIN_RULES:
        if pattern.search(cleaned):
            return section_name
    return None


def classify_canonical_section(
    section_path: list[str],
    block_text: str,
    page_number: int,
    seen_major_section: bool,
) -> CanonicalSection:
    """Classify a block or table into a canonical scientific paper section.

    Matches strict top-level container headings first so subsections such as
    ``3.2. Catalyst Characterization after RCF`` stay inside ``Results & Discussion``
    and paper titles containing ``Reductive Catalytic Fractionation`` stay ``Front Matter``.
    """
    if page_number <= 2 and _INLINE_ABSTRACT_RE.match(block_text.strip()):
        return "Abstract"

    if section_path:
        for heading in section_path:
            matched = _match_strict_heading(heading)
            if matched is not None:
                return matched
        # Only fall back to domain subsection cues on numbered headings or child levels
        for idx, heading in enumerate(section_path):
            if idx == 0 and not _NUMBERED_HEADING_RE.match(heading.strip()):
                continue
            matched = _match_domain_subsection(heading)
            if matched is not None:
                return matched

    if not seen_major_section and page_number == 1:
        return "Front Matter"
    return "Other"


def _escape_md_cell(value: str) -> str:
    cleaned = re.sub(r"\s*\n\s*", " ", value).strip()
    return cleaned.replace("|", "\\|")


def render_clean_table_grid(headers: list[str], rows: list[list[str]]) -> str:
    """Render a clean GFM Markdown grid without duplicating caption or footnotes."""
    max_cols = max([len(headers)] + [len(r) for r in rows] + [0])
    if max_cols == 0:
        return ""
    norm_headers = headers + [""] * (max_cols - len(headers))
    if not any(h.strip() for h in norm_headers) and rows:
        norm_headers = [f"Col_{i + 1}" for i in range(max_cols)]
    lines = [
        "| " + " | ".join(_escape_md_cell(h) for h in norm_headers) + " |",
        "| " + " | ".join("---" for _ in range(max_cols)) + " |",
    ]
    for row in rows:
        padded = row + [""] * (max_cols - len(row))
        lines.append("| " + " | ".join(_escape_md_cell(c) for c in padded) + " |")
    return "\n".join(lines)


def _format_table_chunk_text(
    label: str,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    footnotes: list[str],
    part_note: str | None = None,
) -> str:
    parts: list[str] = []
    header_line = caption if caption != NOT_REPORTED else (label if label != NOT_REPORTED else "Table")
    if part_note:
        header_line = f"{header_line} [{part_note}]"
    parts.append(header_line)
    grid = render_clean_table_grid(headers, rows)
    if grid:
        parts.append(grid)
    if footnotes:
        parts.append("Footnotes:\n" + "\n".join(footnotes))
    return "\n\n".join(parts).strip()


def _extract_matching_snippets(
    preprocessed_blocks: list[PreprocessedBlock],
    target_label: str,
    is_table: bool,
    max_snippets: int = 8,
) -> tuple[list[str], list[str]]:
    """Collect element IDs and verbatim sentences mentioning ``target_label``."""
    ref_ids: list[str] = []
    snippets: list[str] = []
    seen_snip: set[str] = set()

    for blk in preprocessed_blocks:
        if blk.block_type in {"heading", "page_header", "page_footer", "reference", "caption"}:
            continue
        refs = blk.table_refs if is_table else blk.figure_refs
        if target_label not in refs:
            continue
        if blk.element_id not in ref_ids:
            ref_ids.append(blk.element_id)
        for sent in split_scientific_sentences(blk.text):
            s_t, s_f = extract_table_and_figure_refs(sent)
            s_refs = s_t if is_table else s_f
            if target_label in s_refs and sent not in seen_snip:
                seen_snip.add(sent)
                snippets.append(sent)
                if len(snippets) >= max_snippets:
                    return ref_ids, snippets
    return ref_ids, snippets


def _build_section_heading_map(doc: ParsedDocument) -> dict[int, list[str]]:
    """Reconstruct heading hierarchy stacks keyed by ``reading_order``.

    Protects strict major-section containers (e.g., ``Results and Discussion``,
    ``Experimental Section``) from being popped by unnumbered child headings
    that ``docling-layout-heron`` labels ``level=1`` (common in Wiley/RSC PDFs).
    """
    events: list[tuple[int, str, object]] = []
    for b in doc.blocks:
        events.append((b.reading_order, "block", b))
    for t in doc.tables:
        events.append((t.reading_order, "table", t))
    for f in doc.figures:
        events.append((f.reading_order, "figure", f))
    events.sort(key=lambda e: e[0])

    stack: list[tuple[int, str]] = []
    active_major_depth: int | None = None
    order_to_path: dict[int, list[str]] = {}
    for order, kind, obj in events:
        if kind == "block":
            blk = obj  # type: ignore[assignment]
            if blk.block_type == "heading":
                cleaned_heading, _ = clean_scientific_text(blk.text)
                is_strict_major = _match_strict_heading(cleaned_heading) is not None
                if is_strict_major:
                    depth = 1
                    active_major_depth = 1
                else:
                    raw_depth = _infer_heading_depth(cleaned_heading, blk.heading_level)
                    # Keep unnumbered subsections nested beneath the active major section
                    if active_major_depth is not None and not _NUMBERED_HEADING_RE.match(cleaned_heading):
                        depth = max(raw_depth, active_major_depth + 1)
                    else:
                        depth = raw_depth
                while stack and stack[-1][0] >= depth:
                    stack.pop()
                stack.append((depth, cleaned_heading))
            order_to_path[order] = [title for _, title in stack]
        else:
            order_to_path[order] = [title for _, title in stack]
    return order_to_path


def _is_boilerplate_or_title_context(blk: PreprocessedBlock) -> bool:
    return blk.block_type in {"page_header", "page_footer"}


def _is_table_caption_candidate(blk: PreprocessedBlock) -> str | None:
    if blk.block_type == "caption":
        m = _TABLE_LABEL_LOOSE_RE.match(blk.text)
        if m:
            return _normalize_label("Table", m.group(1).split()[-1])
    m = _TABLE_CAPTION_STRICT_RE.match(blk.text)
    if m:
        return _normalize_label("Table", m.group(1).split()[-1])
    return None


def _is_figure_caption_candidate(blk: PreprocessedBlock) -> str | None:
    if blk.block_type == "caption":
        m = _FIGURE_LABEL_LOOSE_RE.match(blk.text)
        if m:
            parts = m.group(1).split()
            return _normalize_label(parts[0], parts[-1])
    m = _FIGURE_CAPTION_STRICT_RE.match(blk.text)
    if m:
        parts = m.group(1).split()
        return _normalize_label(parts[0], parts[-1])
    return None


def _extract_verbatim_slice(
    items: list[PreprocessedBlock],
    include_heading: str | None = None,
) -> str:
    parts = [include_heading] if include_heading else []
    parts.extend(blk.verbatim_text.strip() for blk in items if blk.verbatim_text.strip())
    return "\n\n".join(parts).strip()


def _format_prose_text(
    text_body: str,
    section_path: list[str],
    include_heading: bool,
) -> str:
    if include_heading and section_path:
        breadcrumb = " > ".join(section_path)
        return f"[{breadcrumb}]\n{text_body}".strip()
    return text_body.strip()


def _chunk_prose_group(
    blocks: list[PreprocessedBlock],
    section_path: list[str],
    canonical_section: CanonicalSection,
    doc: ParsedDocument,
    config: ChunkingConfig,
    start_chunk_index: int,
) -> list[TrackedChunk]:
    """Chunk consecutive prose blocks within a single section using sentence boundaries."""
    if not blocks:
        return []

    # Flatten blocks into (sentence_text, verbatim_block_text, element_id, page_number) units
    units: list[tuple[str, str, str, int, list[str], list[str]]] = []
    for blk in blocks:
        sents = split_scientific_sentences(blk.text)
        if not sents:
            continue
        for sent in sents:
            st, sf = extract_table_and_figure_refs(sent)
            units.append((sent, blk.verbatim_text, blk.element_id, blk.page_number, st, sf))

    if not units:
        return []

    chunks: list[TrackedChunk] = []
    cursor = 0
    chunk_idx = start_chunk_index
    prev_chunk_id: str | None = None
    prev_overlap_units: list[tuple[str, str, str, int, list[str], list[str]]] = []

    while cursor < len(units):
        current_units: list[tuple[str, str, str, int, list[str], list[str]]] = []
        overlap_len = 0
        if prev_overlap_units and cursor > 0:
            # Carry sentence overlap only within the same section group
            overlap_text = " ".join(u[0] for u in prev_overlap_units)
            if estimate_tokens(overlap_text) < int(config.target_tokens * 0.45):
                current_units.extend(prev_overlap_units)
                overlap_len = len(overlap_text)

        while cursor < len(units):
            candidate = current_units + [units[cursor]]
            body = " ".join(u[0] for u in candidate)
            formatted = _format_prose_text(body, section_path, config.include_heading_in_chunk_text)
            toks = estimate_tokens(formatted)
            if current_units and toks > config.max_tokens:
                break
            current_units.append(units[cursor])
            cursor += 1
            if toks >= config.target_tokens:
                break

        # Guard against single extremely long sentence failing to advance cursor
        if not current_units:
            current_units.append(units[cursor])
            cursor += 1

        body_text = " ".join(u[0] for u in current_units)
        formatted_text = _format_prose_text(
            body_text, section_path, config.include_heading_in_chunk_text
        )
        elem_ids = list(dict.fromkeys(u[2] for u in current_units))
        pages = sorted({u[3] for u in current_units})
        table_labels = list(dict.fromkeys(lbl for u in current_units for lbl in u[4]))
        fig_labels = list(dict.fromkeys(lbl for u in current_units for lbl in u[5]))

        # Preserve full originating block verbatim text (deduplicated, ordered)
        verbatim_parts: list[str] = []
        seen_elem_v: set[str] = set()
        for u in current_units:
            if u[2] not in seen_elem_v:
                seen_elem_v.add(u[2])
                verbatim_parts.append(u[1].strip())
        verbatim_text = "\n\n".join(verbatim_parts).strip()

        chunk_id = f"{doc.metadata.paper_id}_chk_{chunk_idx:04d}_prose"
        chunks.append(
            TrackedChunk(
                chunk_id=chunk_id,
                chunk_index=chunk_idx,
                chunk_type="prose",
                paper_id=doc.metadata.paper_id,
                doi=doc.metadata.doi,
                title=doc.metadata.title,
                publication_year=doc.metadata.publication_year,
                canonical_section=canonical_section,
                section_path=list(section_path),
                page_start=pages[0],
                page_end=pages[-1],
                page_numbers=pages,
                element_ids=elem_ids,
                table_labels=table_labels,
                figure_labels=fig_labels,
                text=formatted_text,
                verbatim_text=verbatim_text,
                token_estimate=estimate_tokens(formatted_text),
                char_count=len(formatted_text),
                overlap_prev_chunk_id=prev_chunk_id if overlap_len > 0 else None,
                overlap_char_count=overlap_len,
            )
        )
        prev_chunk_id = chunk_id
        if config.overlap_sentences > 0 and cursor < len(units):
            # Only overlap non-repeated tail sentences from current chunk
            tail = current_units[-config.overlap_sentences :]
            prev_overlap_units = tail
        else:
            prev_overlap_units = []
        chunk_idx += 1

    return chunks


def _chunk_linked_table(
    table: LinkedTable,
    doc: ParsedDocument,
    config: ChunkingConfig,
    start_chunk_index: int,
) -> list[TrackedChunk]:
    """Emit a table as 1 atomic chunk, or split strictly on data-row boundaries if oversized."""
    full_text = _format_table_chunk_text(
        label=table.label,
        caption=table.caption,
        headers=table.headers,
        rows=table.rows,
        footnotes=table.footnotes,
    )
    elem_ids = [table.table_id]
    if table.caption_recovered_from_block_id:
        elem_ids.append(table.caption_recovered_from_block_id)
    elem_ids.extend(table.footnote_recovered_from_block_ids)
    table_labels = [table.label] if table.label != NOT_REPORTED else []

    verbatim_base = table.raw_markdown.strip() or full_text
    if table.caption != NOT_REPORTED and table.caption not in verbatim_base:
        verbatim_base = f"{table.caption}\n\n{verbatim_base}"
    for fn in table.footnotes:
        if fn not in verbatim_base:
            verbatim_base = f"{verbatim_base}\n\n{fn}"

    if not table.rows or estimate_tokens(full_text) <= config.table_max_tokens:
        chunk_id = f"{doc.metadata.paper_id}_chk_{start_chunk_index:04d}_table"
        return [
            TrackedChunk(
                chunk_id=chunk_id,
                chunk_index=start_chunk_index,
                chunk_type="table",
                paper_id=doc.metadata.paper_id,
                doi=doc.metadata.doi,
                title=doc.metadata.title,
                publication_year=doc.metadata.publication_year,
                canonical_section=table.canonical_section,
                section_path=list(table.section_path),
                page_start=table.page_number,
                page_end=table.page_number,
                page_numbers=[table.page_number],
                element_ids=elem_ids,
                table_ids=[table.table_id],
                table_labels=table_labels,
                row_indices=list(range(len(table.rows))),
                text=full_text,
                verbatim_text=verbatim_base,
                token_estimate=estimate_tokens(full_text),
                char_count=len(full_text),
            )
        ]

    # Split strictly on complete data-row boundaries while repeating caption + headers + footnotes
    row_groups: list[list[int]] = []
    cur_indices: list[int] = []
    for r_idx in range(len(table.rows)):
        cand_indices = cur_indices + [r_idx]
        cand_rows = [table.rows[i] for i in cand_indices]
        cand_text = _format_table_chunk_text(
            label=table.label,
            caption=table.caption,
            headers=table.headers,
            rows=cand_rows,
            footnotes=table.footnotes,
            part_note="rows X-Y of Z",
        )
        if cur_indices and estimate_tokens(cand_text) > config.table_max_tokens:
            row_groups.append(cur_indices)
            cur_indices = [r_idx]
        else:
            cur_indices = cand_indices
    if cur_indices:
        row_groups.append(cur_indices)

    chunks: list[TrackedChunk] = []
    total_rows = len(table.rows)
    for g_idx, indices in enumerate(row_groups):
        part_note = (
            f"Part {g_idx + 1}/{len(row_groups)}, rows {indices[0] + 1}-{indices[-1] + 1} of {total_rows}"
        )
        sel_rows = [table.rows[i] for i in indices]
        text = _format_table_chunk_text(
            label=table.label,
            caption=table.caption,
            headers=table.headers,
            rows=sel_rows,
            footnotes=table.footnotes,
            part_note=part_note,
        )
        c_idx = start_chunk_index + g_idx
        chunk_id = f"{doc.metadata.paper_id}_chk_{c_idx:04d}_table_row_group"
        chunks.append(
            TrackedChunk(
                chunk_id=chunk_id,
                chunk_index=c_idx,
                chunk_type="table_row_group",
                paper_id=doc.metadata.paper_id,
                doi=doc.metadata.doi,
                title=doc.metadata.title,
                publication_year=doc.metadata.publication_year,
                canonical_section=table.canonical_section,
                section_path=list(table.section_path),
                page_start=table.page_number,
                page_end=table.page_number,
                page_numbers=[table.page_number],
                element_ids=elem_ids,
                table_ids=[table.table_id],
                table_labels=table_labels,
                row_indices=indices,
                text=text,
                verbatim_text=text,
                token_estimate=estimate_tokens(text),
                char_count=len(text),
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Main Module 2 Entry Point
# ---------------------------------------------------------------------------
def preprocess_and_chunk_document(
    doc: ParsedDocument,
    config: ChunkingConfig | None = None,
) -> PreprocessedDocument:
    """Run preprocessing, section classification, table/figure linking, and chunking."""
    cfg = config or ChunkingConfig()
    warnings: list[str] = []
    order_to_path = _build_section_heading_map(doc)

    # 1. Preprocess all blocks with reconstructed hierarchy & canonical section
    preprocessed_blocks: list[PreprocessedBlock] = []
    seen_major_section = False
    for blk in sorted(doc.blocks, key=lambda b: b.reading_order):
        cleaned_text, transforms = clean_scientific_text(blk.text)
        section_path = order_to_path.get(blk.reading_order, blk.section_path)
        canonical = classify_canonical_section(
            section_path=section_path,
            block_text=cleaned_text,
            page_number=blk.page_number,
            seen_major_section=seen_major_section,
        )
        if canonical not in {"Front Matter", "Other"}:
            seen_major_section = True
        t_refs, f_refs = extract_table_and_figure_refs(cleaned_text)
        preprocessed_blocks.append(
            PreprocessedBlock(
                element_id=blk.element_id,
                paper_id=blk.paper_id,
                block_type=blk.block_type,
                reading_order=blk.reading_order,
                page_number=blk.page_number,
                raw_section_path=list(blk.section_path),
                section_path=section_path,
                canonical_section=canonical,
                text=cleaned_text,
                verbatim_text=blk.text,
                cleaned_transformations=transforms,
                table_refs=t_refs,
                figure_refs=f_refs,
                source_backend=blk.source_backend,
            )
        )

    consumed_block_ids: set[str] = set()
    table_captions_recovered = 0
    table_footnotes_recovered = 0

    # 2. Link tables with orphan captions, immediate footnotes, and prose references
    linked_tables: list[LinkedTable] = []
    table_label_to_id: dict[str, str] = {}
    for tbl in sorted(doc.tables, key=lambda t: t.reading_order):
        t_section_path = order_to_path.get(tbl.reading_order, tbl.section_path)
        t_canonical = classify_canonical_section(
            section_path=t_section_path,
            block_text=tbl.caption if tbl.caption != NOT_REPORTED else "",
            page_number=tbl.page_number,
            seen_major_section=True,
        )
        caption, _ = clean_scientific_text(tbl.caption) if tbl.caption != NOT_REPORTED else (NOT_REPORTED, [])
        label = tbl.label
        footnotes = [clean_scientific_text(fn)[0] for fn in tbl.footnotes if fn.strip()]
        cap_recovered_from: str | None = None
        fn_recovered_from: list[str] = []

        # Recover missing table caption from adjacent block on same page
        if caption == NOT_REPORTED:
            candidates = [
                b
                for b in preprocessed_blocks
                if b.element_id not in consumed_block_ids
                and b.page_number == tbl.page_number
                and abs(b.reading_order - tbl.reading_order) <= 4
                and b.block_type in {"caption", "paragraph", "footnote"}
            ]
            candidates.sort(key=lambda b: abs(b.reading_order - tbl.reading_order))
            for cand in candidates:
                cand_label = _is_table_caption_candidate(cand)
                if cand_label is not None:
                    caption = cand.text
                    label = cand_label
                    cap_recovered_from = cand.element_id
                    consumed_block_ids.add(cand.element_id)
                    table_captions_recovered += 1
                    break

        # Recover unattached table footnotes immediately following the table
        following = [
            b
            for b in preprocessed_blocks
            if b.element_id not in consumed_block_ids
            and b.page_number == tbl.page_number
            and tbl.reading_order < b.reading_order <= tbl.reading_order + 3
        ]
        for cand in following:
            if cand.block_type == "heading":
                break
            if (
                cand.block_type == "footnote"
                or (cand.block_type == "paragraph" and len(cand.text) <= 500 and _TABLE_FOOTNOTE_RE.match(cand.text))
            ):
                if cand.text not in footnotes:
                    footnotes.append(cand.text)
                    fn_recovered_from.append(cand.element_id)
                    consumed_block_ids.add(cand.element_id)
                    table_footnotes_recovered += 1

        if label != NOT_REPORTED:
            norm_lbl = _normalize_label("Table", label.split()[-1])
            label = norm_lbl
            table_label_to_id[label] = tbl.table_id

        clean_headers = [clean_scientific_text(h)[0] for h in tbl.headers]
        clean_rows = [[clean_scientific_text(c)[0] for c in row] for row in tbl.rows]
        clean_grid_md = render_clean_table_grid(clean_headers, clean_rows)
        basis_blob = " ".join([caption, *footnotes, *clean_headers])
        has_basis = bool(_YIELD_BASIS_CUE_RE.search(basis_blob))

        linked_tables.append(
            LinkedTable(
                table_id=tbl.table_id,
                paper_id=tbl.paper_id,
                label=label,
                caption=caption,
                footnotes=footnotes,
                page_number=tbl.page_number,
                reading_order=tbl.reading_order,
                section_path=t_section_path,
                canonical_section=t_canonical,
                headers=clean_headers,
                rows=clean_rows,
                markdown=clean_grid_md,
                raw_markdown=tbl.markdown,
                caption_recovered_from_block_id=cap_recovered_from,
                footnote_recovered_from_block_ids=fn_recovered_from,
                has_yield_basis_cue=has_basis,
                source_backend=tbl.source_backend,
            )
        )

    # 3. Link native figures + recover paragraph-emitted Figure/Scheme captions
    linked_figures: list[LinkedFigure] = []
    seen_fig_labels: set[str] = set()
    figure_label_to_id: dict[str, str] = {}
    for fig in sorted(doc.figures, key=lambda f: f.reading_order):
        f_path = order_to_path.get(fig.reading_order, fig.section_path)
        f_canon = classify_canonical_section(
            section_path=f_path,
            block_text=fig.caption if fig.caption != NOT_REPORTED else "",
            page_number=fig.page_number,
            seen_major_section=True,
        )
        caption, _ = clean_scientific_text(fig.caption) if fig.caption != NOT_REPORTED else (NOT_REPORTED, [])
        label = fig.label
        if label != NOT_REPORTED:
            parts = label.split()
            label = _normalize_label(parts[0], parts[-1])
            seen_fig_labels.add(label)
            figure_label_to_id[label] = fig.figure_id
        linked_figures.append(
            LinkedFigure(
                figure_id=fig.figure_id,
                paper_id=fig.paper_id,
                label=label,
                caption=caption,
                page_number=fig.page_number,
                reading_order=fig.reading_order,
                section_path=f_path,
                canonical_section=f_canon,
                source_backend=fig.source_backend,
            )
        )

    recovered_fig_counter = len(linked_figures)
    figures_recovered = 0
    for blk in preprocessed_blocks:
        if blk.element_id in consumed_block_ids or blk.block_type not in {"caption", "paragraph"}:
            continue
        cand_label = _is_figure_caption_candidate(blk)
        if cand_label is None or cand_label in seen_fig_labels:
            continue
        recovered_fig_counter += 1
        fig_id = f"{doc.metadata.paper_id}_fig{recovered_fig_counter:02d}"
        seen_fig_labels.add(cand_label)
        figure_label_to_id[cand_label] = fig_id
        consumed_block_ids.add(blk.element_id)
        figures_recovered += 1
        linked_figures.append(
            LinkedFigure(
                figure_id=fig_id,
                paper_id=doc.metadata.paper_id,
                label=cand_label,
                caption=blk.text,
                page_number=blk.page_number,
                reading_order=blk.reading_order,
                section_path=list(blk.section_path),
                canonical_section=blk.canonical_section,
                recovered_from_block_id=blk.element_id,
                source_backend=blk.source_backend,
            )
        )
    linked_figures.sort(key=lambda f: f.reading_order)

    # 4. Populate prose cross-references onto linked tables and figures
    active_prose_blocks = [
        b
        for b in preprocessed_blocks
        if b.element_id not in consumed_block_ids and not _is_boilerplate_or_title_context(b)
    ]
    for lt in linked_tables:
        if lt.label != NOT_REPORTED:
            r_ids, snips = _extract_matching_snippets(active_prose_blocks, lt.label, is_table=True)
            lt.referencing_element_ids = r_ids
            lt.referencing_snippets = snips
    for lf in linked_figures:
        if lf.label != NOT_REPORTED:
            r_ids, snips = _extract_matching_snippets(active_prose_blocks, lf.label, is_table=False)
            lf.referencing_element_ids = r_ids
            lf.referencing_snippets = snips

    # 5. Build ordered stream of chunkable events (prose blocks, tables, figures)
    events: list[tuple[int, str, object]] = []
    blocks_dropped_boilerplate = 0
    blocks_dropped_references = 0
    for blk in preprocessed_blocks:
        if blk.element_id in consumed_block_ids:
            continue
        if _is_boilerplate_or_title_context(blk):
            blocks_dropped_boilerplate += 1
            continue
        if blk.block_type == "heading":
            # Headings propagate via section_path and chunk breadcrumbs
            continue
        if blk.canonical_section == "References" and not cfg.include_references:
            blocks_dropped_references += 1
            continue
        if blk.block_type == "equation" and not cfg.include_equations:
            continue
        events.append((blk.reading_order, "block", blk))

    for lt in linked_tables:
        events.append((lt.reading_order, "table", lt))
    if cfg.include_figure_captions:
        for lf in linked_figures:
            if lf.caption != NOT_REPORTED:
                events.append((lf.reading_order, "figure", lf))
    events.sort(key=lambda e: e[0])

    # 6. Emit TrackedChunks preserving strict section & experiment boundaries
    chunks: list[TrackedChunk] = []
    prose_buffer: list[PreprocessedBlock] = []
    buffer_section: CanonicalSection | None = None
    buffer_path: list[str] = []

    def _flush_prose() -> None:
        nonlocal prose_buffer, buffer_section, buffer_path
        if prose_buffer and buffer_section is not None:
            new_chunks = _chunk_prose_group(
                blocks=prose_buffer,
                section_path=buffer_path,
                canonical_section=buffer_section,
                doc=doc,
                config=cfg,
                start_chunk_index=len(chunks),
            )
            chunks.extend(new_chunks)
        prose_buffer = []
        buffer_section = None
        buffer_path = []

    for _, kind, obj in events:
        if kind == "block":
            blk = obj  # type: ignore[assignment]
            if blk.block_type == "equation":
                _flush_prose()
                c_idx = len(chunks)
                eq_text = _format_prose_text(
                    blk.text, blk.section_path, cfg.include_heading_in_chunk_text
                )
                chunks.append(
                    TrackedChunk(
                        chunk_id=f"{doc.metadata.paper_id}_chk_{c_idx:04d}_equation",
                        chunk_index=c_idx,
                        chunk_type="equation",
                        paper_id=doc.metadata.paper_id,
                        doi=doc.metadata.doi,
                        title=doc.metadata.title,
                        publication_year=doc.metadata.publication_year,
                        canonical_section=blk.canonical_section,
                        section_path=list(blk.section_path),
                        page_start=blk.page_number,
                        page_end=blk.page_number,
                        page_numbers=[blk.page_number],
                        element_ids=[blk.element_id],
                        text=eq_text,
                        verbatim_text=blk.verbatim_text,
                        token_estimate=estimate_tokens(eq_text),
                        char_count=len(eq_text),
                    )
                )
                continue

            if (
                prose_buffer
                and (blk.canonical_section != buffer_section or blk.section_path != buffer_path)
            ):
                _flush_prose()
            if not prose_buffer:
                buffer_section = blk.canonical_section
                buffer_path = list(blk.section_path)
            prose_buffer.append(blk)
            continue

        if kind == "table":
            _flush_prose()
            lt = obj  # type: ignore[assignment]
            chunks.extend(_chunk_linked_table(lt, doc, cfg, start_chunk_index=len(chunks)))
            continue

        if kind == "figure":
            _flush_prose()
            lf = obj  # type: ignore[assignment]
            c_idx = len(chunks)
            fig_text = _format_prose_text(
                lf.caption, lf.section_path, cfg.include_heading_in_chunk_text
            )
            elem_ids = [lf.figure_id]
            if lf.recovered_from_block_id:
                elem_ids.append(lf.recovered_from_block_id)
            fig_labels = [lf.label] if lf.label != NOT_REPORTED else []
            chunks.append(
                TrackedChunk(
                    chunk_id=f"{doc.metadata.paper_id}_chk_{c_idx:04d}_figure_caption",
                    chunk_index=c_idx,
                    chunk_type="figure_caption",
                    paper_id=doc.metadata.paper_id,
                    doi=doc.metadata.doi,
                    title=doc.metadata.title,
                    publication_year=doc.metadata.publication_year,
                    canonical_section=lf.canonical_section,
                    section_path=list(lf.section_path),
                    page_start=lf.page_number,
                    page_end=lf.page_number,
                    page_numbers=[lf.page_number],
                    element_ids=elem_ids,
                    figure_ids=[lf.figure_id],
                    figure_labels=fig_labels,
                    text=fig_text,
                    verbatim_text=lf.caption,
                    token_estimate=estimate_tokens(fig_text),
                    char_count=len(fig_text),
                )
            )
    _flush_prose()

    # Backfill resolved table_ids and figure_ids on prose chunks citing known labels
    for chk in chunks:
        if chk.chunk_type == "prose":
            resolved_tids = [
                table_label_to_id[lbl] for lbl in chk.table_labels if lbl in table_label_to_id
            ]
            resolved_fids = [
                figure_label_to_id[lbl] for lbl in chk.figure_labels if lbl in figure_label_to_id
            ]
            if resolved_tids:
                chk.table_ids = list(dict.fromkeys(resolved_tids))
            if resolved_fids:
                chk.figure_ids = list(dict.fromkeys(resolved_fids))

    # 7. Diagnostics & warnings
    section_counter = Counter(c.canonical_section for c in chunks)
    type_counter = Counter(c.chunk_type for c in chunks)
    tok_values = [c.token_estimate for c in chunks]
    avg_toks = round(sum(tok_values) / len(tok_values), 1) if tok_values else 0.0
    max_toks = max(tok_values) if tok_values else 0

    for lt in linked_tables:
        if lt.caption == NOT_REPORTED:
            warnings.append(f"Table {lt.table_id} (page {lt.page_number}) has no linked caption.")
        if not lt.has_yield_basis_cue:
            warnings.append(
                f"Table {lt.table_id} ({lt.label}, page {lt.page_number}) has no explicit yield/basis cue in header, caption, or footnotes."
            )

    stats = ChunkingStats(
        total_blocks_in=len(doc.blocks),
        blocks_dropped_boilerplate=blocks_dropped_boilerplate,
        blocks_dropped_references=blocks_dropped_references,
        blocks_consumed_into_tables_or_figures=len(consumed_block_ids),
        total_chunks=len(chunks),
        prose_chunks=type_counter["prose"],
        table_chunks=type_counter["table"],
        table_row_group_chunks=type_counter["table_row_group"],
        figure_caption_chunks=type_counter["figure_caption"],
        equation_chunks=type_counter["equation"],
        methods_chunks=section_counter["Experimental Methods"],
        results_chunks=section_counter["Results & Discussion"],
        abstract_chunks=section_counter["Abstract"],
        avg_chunk_tokens=avg_toks,
        max_chunk_tokens=max_toks,
        total_tables=len(linked_tables),
        tables_with_captions=sum(1 for t in linked_tables if t.caption != NOT_REPORTED),
        tables_with_footnotes=sum(1 for t in linked_tables if len(t.footnotes) > 0),
        tables_with_prose_refs=sum(1 for t in linked_tables if len(t.referencing_element_ids) > 0),
        table_captions_recovered=table_captions_recovered,
        table_footnotes_recovered=table_footnotes_recovered,
        total_figures=len(linked_figures),
        figures_recovered_from_paragraphs=figures_recovered,
        figures_with_prose_refs=sum(1 for f in linked_figures if len(f.referencing_element_ids) > 0),
    )

    return PreprocessedDocument(
        processed_at_utc=datetime.now(timezone.utc),
        paper_id=doc.metadata.paper_id,
        doi=doc.metadata.doi,
        title=doc.metadata.title,
        publication_year=doc.metadata.publication_year,
        source_parser_backend=doc.parser_backend,
        section_counts=dict(section_counter),
        linked_tables=linked_tables,
        linked_figures=linked_figures,
        chunks=chunks,
        warnings=warnings,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# CLI runner (supports single parsed JSON or batch directory)
# ---------------------------------------------------------------------------
def _discover_parsed_jsons(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".json":
            raise ValueError(f"Expected a JSON file: {input_path}")
        return [input_path.resolve()]
    if input_path.is_dir():
        return sorted(
            p.resolve()
            for p in input_path.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".json"
            and p.name != "ingestion_manifest.json"
        )
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def _write_jsonl(chunks: Iterable[TrackedChunk], out_path: Path) -> int:
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Module 2: Preprocess, classify sections, link tables/figures, and chunk parsed PDFs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=settings.resolved_parsed_docs_dir,
        help="Parsed document JSON file or directory (default: data/parsed).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.resolved_processed_chunks_dir,
        help="Output directory for preprocessed JSON, chunks JSONL, and manifest (default: data/chunks).",
    )
    parser.add_argument("--target-tokens", type=int, default=380)
    parser.add_argument("--max-tokens", type=int, default=520)
    parser.add_argument("--overlap-sentences", type=int, default=1)
    parser.add_argument("--table-max-tokens", type=int, default=750)
    parser.add_argument("--include-references", action="store_true")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    input_path = args.input if args.input.is_absolute() else args.input.resolve()
    output_dir = args.output_dir if args.output_dir.is_absolute() else args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = ChunkingConfig(
        target_tokens=args.target_tokens,
        max_tokens=args.max_tokens,
        overlap_sentences=args.overlap_sentences,
        table_max_tokens=args.table_max_tokens,
        include_references=args.include_references,
    )

    json_files = _discover_parsed_jsons(input_path)
    if not json_files:
        logger.warning("No parsed document JSON files found at %s.", input_path)
        return 0

    started_at = datetime.now(timezone.utc)
    all_chunks: list[TrackedChunk] = []
    results: list[ChunkingRunFileResult] = []
    succeeded = 0
    failed = 0

    for jpath in json_files:
        try:
            doc = ParsedDocument.model_validate_json(jpath.read_text(encoding="utf-8"))
            processed = preprocess_and_chunk_document(doc, config=cfg)
            out_json = output_dir / f"{processed.paper_id}_preprocessed.json"
            out_json.write_text(processed.model_dump_json(indent=2), encoding="utf-8")
            all_chunks.extend(processed.chunks)
            succeeded += 1
            results.append(
                ChunkingRunFileResult(
                    source_json=str(jpath),
                    paper_id=processed.paper_id,
                    status="succeeded",
                    output_json=str(out_json),
                    num_chunks=processed.stats.total_chunks,
                    num_tables=processed.stats.total_tables,
                    num_figures=processed.stats.total_figures,
                    methods_chunks=processed.stats.methods_chunks,
                    results_chunks=processed.stats.results_chunks,
                )
            )
        except Exception as exc:
            logger.exception("Failed to preprocess %s", jpath.name)
            failed += 1
            results.append(
                ChunkingRunFileResult(
                    source_json=str(jpath),
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    jsonl_path = output_dir / "conventional_chunks.jsonl"
    total_chunks = _write_jsonl(all_chunks, jsonl_path)
    summary = ChunkingRunSummary(
        started_at_utc=started_at,
        finished_at_utc=datetime.now(timezone.utc),
        input_path=str(input_path),
        output_dir=str(output_dir),
        output_jsonl=str(jsonl_path),
        config=cfg,
        total_papers=len(json_files),
        succeeded=succeeded,
        failed=failed,
        total_chunks=total_chunks,
        results=results,
    )
    manifest_path = output_dir / "chunking_manifest.json"
    manifest_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    print("\n=== Module 2 Preprocessing & Chunking Summary ===")
    print(f"Papers: {summary.total_papers} | Succeeded: {succeeded} | Failed: {failed} | Total chunks: {total_chunks}")
    print("-" * 92)
    print(f"{'Paper ID':<34} {'Status':<11} {'Chunks':>7} {'Meth':>5} {'Res':>5} {'Tbl':>4} {'Fig':>4}")
    print("-" * 92)
    for r in results:
        pid = (r.paper_id or Path(r.source_json).stem)[:33]
        print(
            f"{pid:<34} {r.status:<11} {r.num_chunks:>7} "
            f"{r.methods_chunks:>5} {r.results_chunks:>5} {r.num_tables:>4} {r.num_figures:>4}"
        )
        if r.error:
            print(f"   [ERROR] {r.error}")
    print("-" * 92)
    print(f"Chunks JSONL: {jsonl_path}")
    print(f"Manifest:     {manifest_path}\n")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
