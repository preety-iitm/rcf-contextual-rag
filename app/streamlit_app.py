"""Interactive Streamlit Demo for rcf-contextual-rag (6-Category Upgrade).

Connects directly to:
- Local disk Qdrant (`data/qdrant_db`: `rcf_conventional` & `rcf_contextual`)
- Local embeddings (`Qwen/Qwen3-Embedding-0.6B`) + BM25 + FlashRank reranker
- Unified free-tier LLM client (no Groq):
  `gemini-helium` -> `gemini-4-hydrogen` -> `nvidia/nemotron-3-ultra-550b-a55b:free`
- Extracted 6-category outputs (`data/extracted/experiments.jsonl`,
  `data/extracted/experiments_dataset.csv`, `data/extracted/*_methods_card.json`)
- Module 7 evaluation artifacts (`data/eval/*`) when present

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.llm.client import (
    AllProvidersFailedError,
    FreeTierLLMClient,
    NoConfiguredProviderError,
    build_all_provider_endpoints,
    build_interactive_providers,
    check_provider_readiness,
)
from src.rag.contextual import CONTEXTUAL_COLLECTION
from src.rag.conventional import CONVENTIONAL_COLLECTION, ConventionalRAGPipeline
from src.rag.qa_pipeline import EvidenceGroundedQAPipeline
from src.retrieval.embeddings import BgeM3DenseEncoder
from src.retrieval.reranker import build_reranker
from src.retrieval.vector_store import LocalQdrantStore, RetrievedChunk, SearchFilter
from src.schemas.document import NOT_REPORTED, ParsedDocument
from src.schemas.evaluation import BenchmarkReport
from src.schemas.experiment import ExperimentRecord, PaperMethodsCard

# Five core sample queries anchored to the uploaded RCF corpus (Tab 1 buttons)
SAMPLE_QUERIES: tuple[str, ...] = (
    "Compare aromatic monomer yields and reaction conditions for wheat straw RCF under H2 vs. H2-free (N2) atmospheres.",
    "Which catalysts and temperatures achieved the highest delignification and monomer yield on sugarcane bagasse, and what were the yield bases?",
    "How does adding 0.1 M H3PO4 affect monomer yield and carbohydrate retention on corn stover vs. wheat straw?",
    "Compare Ru/C, Pd/C, Pt/C, and Ni/C on poplar sawdust under H2-free vs. 30 bar H2 conditions.",
    "Which studies used non-noble catalysts (Co, MoS2, Mo_xC, Raney-Ni) and what reactor volumes and pressures were used?",
)

# Ten scenarios targeting structural failure modes where Conventional RAG fails
# and Contextual RAG succeeds (displayed in a dedicated Tab 1 dropdown).
CONTEXTUAL_ADVANTAGE_QUERIES: tuple[dict[str, str], ...] = (
    {
        "id": "C1",
        "title": "Missing Methods Context Inside Table Chunks",
        "scope": "Brienza 2023 + multi-paper",
        "query": "In the wheat straw H2-free RCF study (Brienza 2023), what reactor type, reactor volume, biomass particle size, and catalyst-to-biomass ratio were used for the runs reported in Table 1?",
        "why_conventional_fails": "Table 1 only lists Gas, Pressure, Time, and Yields—it never mentions `Parr batch reactor`, `300 mL`, `2 mm`, or `0.3 g Ru/C per 3 g biomass` (those sit on p. 12 in Experimental Section). Top-k dense retrieval on Table 1 misses them.",
        "why_contextual_works": "Pass-1 `PaperMethodsCard` injects the reactor, volume, milling size, and catalyst-to-biomass ratio directly into Table 1's `contextual_prefix`.",
    },
    {
        "id": "C2",
        "title": "Negation Trap: H2 vs. H2-Free (N2)",
        "scope": "Brienza 2023 + multi-paper",
        "query": "List the phenolic monomer yields obtained specifically under H2-free (N2) conditions—excluding runs with external H2 gas—in Brienza 2023 at 250 °C and 30 bar.",
        "why_conventional_fails": "Dense embeddings map \"H2\" and \"H2-free\" almost identically in vector space, frequently returning Table 1 Entries 1–3 (`30 bar H2`, `25.2–27.5 wt%`) instead of Entries 10–12 (`30 bar N2`, `10.4–12.4 wt%`).",
        "why_contextual_works": "Hybrid BM25 + exact table/row `experiment_id` linkage (`EXP_010`–`EXP_012`, `EXP_013`–`EXP_021`) keeps `gas_atmosphere` separated per run.",
    },
    {
        "id": "C3",
        "title": "Implicit Conditions in Results Prose",
        "scope": "Brienza 2023 + multi-paper",
        "query": "For the 200 °C methanol run that achieved 18.2 ± 1.6 wt% phenolic monomers with aqueous H3PO4, what biomass, catalyst, gas pressure, and reactor volume were used—and what exact run ID is it?",
        "why_conventional_fails": "Results prose referring to Table 3 Entry 3 assumes the reader already knows it is wheat straw, `Ru/C`, `30 bar N2`, `120 mL MeOH`, `300 mL Parr reactor`.",
        "why_contextual_works": "Contextual prefix binds `PaperMethodsCard` + Table 3 context to the chunk and links directly to `EXP_024` (with `0.1 M H3PO4` vs. `EXP_027` without acid at `10.7 ± 1.0 wt%`).",
    },
    {
        "id": "C4",
        "title": "Yield-Basis Conflation Trap",
        "scope": "Multi-paper + basis check on Brienza 2023",
        "query": "Compare the highest lignin oil yield and phenolic monomer yield across Brienza 2023 and the sugarcane bagasse / poplar studies without conflating wt% on initial AIL, wt% on Klason lignin, and wt% on dry biomass.",
        "why_conventional_fails": "Table headers just say `Yield [wt%]`, while the calculation basis lives in table footnotes (`[c]`) or Experimental Methods. Conventional RAG compares raw percentages directly as if denominators matched.",
        "why_contextual_works": "`yield_basis` is stored in Qdrant payloads, surfaced inside every chunk's prefix, and triggers an explicit basis-mismatch warning in `EvidenceGroundedQAPipeline`.",
    },
    {
        "id": "C5",
        "title": "Unit Mismatch Across Papers (bar vs. MPa, min vs. h)",
        "scope": "Multi-paper",
        "query": "Which RCF experiments across the corpus operated at exactly 3.0 MPa initial pressure and 3.0 h reaction time, even if the paper reported pressure in bar or time in minutes?",
        "why_conventional_fails": "Exact lexical/embedding queries for \"3.0 MPa\" miss papers written as \"30 bar\" (like Brienza 2023) or \"180 min\".",
        "why_contextual_works": "Deterministic unit normalization in `experiments_dataset.csv` (`30 bar → 3.0 MPa`, `180 min → 3.0 h`) enables exact numeric matching while keeping `*_raw` strings verbatim.",
    },
    {
        "id": "C6",
        "title": "Native Lignin-First vs. Pretreated Biomass Negation",
        "scope": "Multi-paper",
        "query": "Return only native, unpretreated (milled/sieved only) lignin-first RCF runs—exclude any acid, alkaline, organosolv, or microwave-pretreated biomass studies.",
        "why_conventional_fails": "Dense embeddings match words like \"pretreated\" and \"unpretreated\" similarly and retrieve pretreatment papers because the term \"pretreatment\" appears heavily in both.",
        "why_contextual_works": "The Qdrant boolean payload filter `pretreatment_applied=False` deterministically excludes every pretreated study before ranking.",
    },
    {
        "id": "C7",
        "title": "Exact Chemical Notation & Catalyst Formula Retrieval",
        "scope": "Brienza 2023 + multi-paper",
        "query": "Compare monomer yield and solvent choice for iPrOH vs. EtOH vs. MeOH with Ru/C under N2, and contrast with MoS2 or molybdenum-based catalysts in the corpus.",
        "why_conventional_fails": "Dense-only embeddings often smear short chemical abbreviations (`iPrOH`, `EtOH`, `MeOH`, `MoS2`, `Ru/C`) and miss exact formula matches split by subword tokenizers.",
        "why_contextual_works": "Chemistry-aware sparse BM25 fused via RRF preserves exact chemical tokens alongside `Qwen3-Embedding-0.6B` semantics.",
    },
    {
        "id": "C8",
        "title": "Multi-Faceted Catalyst + Feedstock + Reactor Filter",
        "scope": "Multi-paper",
        "query": "Show only experiments using non-noble active metals (e.g., Mo, Co, Ni) in batch autoclaves, listing catalyst, support, feedstock, temperature, pressure, and monomer yield with basis.",
        "why_conventional_fails": "Top-k dense retrieval over 27 papers gets dominated by common noble-metal `Ru/C` and `Pd/C` RCF papers, pushing rare `MoS2` / `Mo` / `Ni` runs out of the top-5.",
        "why_contextual_works": "Qdrant payload filtering on `active_metal` + `reactor_type` isolates non-noble batch runs before LLM synthesis.",
    },
    {
        "id": "C9",
        "title": "Preventing Cross-Experiment Bleeding in Comparative Prose",
        "scope": "Brienza 2023 + multi-paper",
        "query": "In the alcohol solvent comparison (Table 2, MeOH vs. EtOH vs. iPrOH at 30 bar N2, 250 °C, 6 h), map each solvent strictly to its own oil yield, phenolic monomer yield, and C5/C6 derivative yield—without mixing values across solvents.",
        "why_conventional_fails": "When a chunk compares 3 solvents across consecutive sentences or table rows without explicit row boundaries, LLMs frequently pair EtOH's `124 ± 4 wt%` oil yield with MeOH's or iPrOH's monomer yield.",
        "why_contextual_works": "Atomic 1-row-per-run `ExperimentRecord` mapping (`EXP_015` = MeOH, `EXP_018` = EtOH, `EXP_021` = iPrOH) plus the `same_experiment_bound=False` guardrail prevents cross-row mixing.",
    },
    {
        "id": "C10",
        "title": "Replicate & Exact Provenance Disambiguation",
        "scope": "Brienza 2023 + multi-paper",
        "query": "Which entries in Brienza 2023 report the exact same baseline MeOH / 30 bar N2 / 250 °C conditions in two separate tables, and what are their exact Table numbers, Entry numbers, page numbers, DOIs, and EXP_IDs?",
        "why_conventional_fails": "Raw chunking drops structured table-entry identity and has no cross-table `EXP_ID` registry—it either conflates them into one entry or guesses page/entry labels.",
        "why_contextual_works": "Each table row retains its own `experiment_id`, `source_element`, `page_number`, `doi`, and `verbatim_evidence` (`EXP_010`–`EXP_012` in Table 1 Entries 10–12 vs. `EXP_013`–`EXP_015` in Table 2 Entries 1–3).",
    },
)

# Retained 10-question tuple for smoke-test compatibility
DEFAULT_PRESET_QUESTIONS: tuple[str, ...] = SAMPLE_QUERIES + (
    "How does catalyst support influence lignin monomer yield in the corpus?",
    "Compare ethanol, methanol, and isopropanol as solvents in H2-free RCF.",
    "Which studies and runs report high delignification and what calculation basis is used?",
    "What are the differences in reactor configurations and operating volumes across studies?",
    "Retrieve all reported experimental conditions for a specific research paper in the corpus.",
)

MODE_CONTEXTUAL = "Contextual RAG (Recommended)"
MODE_CONVENTIONAL = "Conventional RAG (Baseline)"
MODE_SIDE_BY_SIDE = "Side-by-Side Comparison (Conventional vs. Contextual)"

TIER_FAST_LABEL = "Fast NIM"
TIER_DEEP_LABEL = "Default NIM"

_CITATION_BRACKET_RE = re.compile(
    r"\[([^\[\]\n]*(?:10\.\d{4,}/|EXP_\d+|\bp\.\s*\d+|\bpp\.\s*\d+|Table\s+\d+|Fig(?:ure)?\.?\s*\d+|DOI:)[^\[\]\n]*)\]"
)

_LOCK_ERROR_MARKERS = (
    "already accessed by another instance",
    "lock",
    "temporarily unavailable",
    "resource busy",
)


# ---------------------------------------------------------------------------
# Pure, Streamlit-free helper functions (directly testable in pytest)
# ---------------------------------------------------------------------------
def _mtime_signature(paths: list[Path]) -> str:
    parts: list[str] = []
    for p in paths:
        if p.exists():
            parts.append(f"{p.name}:{p.stat().st_mtime_ns}")
        else:
            parts.append(f"{p.name}:missing")
    return "|".join(parts)


def sanitize_upload_filename(filename: str) -> str:
    stem = Path(filename).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "uploaded_paper"
    return f"{safe_stem}.pdf"


def is_qdrant_lock_error(exc: BaseException) -> bool:
    if isinstance(exc, (BlockingIOError, PermissionError)):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _LOCK_ERROR_MARKERS)


def format_citations_html(text: str) -> str:
    """Wrap inline scientific citations in subtle highlight pills without breaking Markdown."""
    if not text:
        return ""

    def _repl(match: re.Match[str]) -> str:
        inner = html.escape(match.group(1).strip())
        return f'<span class="rcf-cite">[{inner}]</span>'

    return _CITATION_BRACKET_RE.sub(_repl, text)


def count_inline_citations(text: str) -> int:
    if not text:
        return 0
    return len(_CITATION_BRACKET_RE.findall(text))


def display_val(value: Any) -> str:
    if value is None:
        return NOT_REPORTED
    if isinstance(value, float) and pd.isna(value):
        return NOT_REPORTED
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return NOT_REPORTED
    return s


def load_dataset_safe(datasets_dir: Path) -> tuple[pd.DataFrame, str]:
    """Load `experiments_dataset.csv`, `experiments.parquet`, or `experiments.csv` safely."""
    candidates = [
        datasets_dir / "experiments_dataset.csv",
        datasets_dir / "experiments.parquet",
        datasets_dir / "experiments.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            if path.suffix == ".parquet":
                return pd.read_parquet(path), str(path)
            return pd.read_csv(path), str(path)
        except Exception as exc:
            return pd.DataFrame(), f"Failed to load {path.name}: {exc}"
    return pd.DataFrame(), ""


def load_experiment_records_safe(jsonl_path: Path) -> list[ExperimentRecord]:
    """Load structured 6-category `ExperimentRecord` rows from `experiments.jsonl`."""
    if not jsonl_path.exists():
        return []
    records: list[ExperimentRecord] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            records.append(ExperimentRecord.model_validate_json(line))
        except Exception:
            continue
    return records


def load_methods_cards_safe(extracted_dir: Path) -> dict[str, PaperMethodsCard]:
    """Load Pass-1 `PaperMethodsCard` JSON files keyed by `paper_id`."""
    cards: dict[str, PaperMethodsCard] = {}
    if not extracted_dir.exists():
        return cards
    for path in sorted(extracted_dir.glob("*_methods_card.json")):
        try:
            card = PaperMethodsCard.model_validate_json(path.read_text(encoding="utf-8"))
            cards[card.paper_id] = card
        except Exception:
            continue
    return cards


def load_evaluation_safe(eval_dir: Path) -> dict[str, Any]:
    """Load Module 7 evaluation artifacts if present (`json`, `csv`, or `md`)."""
    payload: dict[str, Any] = {
        "summary_df": pd.DataFrame(),
        "report": None,
        "raw_json": None,
        "report_md": "",
        "available": False,
        "source_files": [],
    }
    if not eval_dir.exists():
        return payload

    for csv_name in ("evaluation_summary.csv", "evaluation_report.csv"):
        csv_path = eval_dir / csv_name
        if csv_path.exists():
            try:
                payload["summary_df"] = pd.read_csv(csv_path)
                payload["available"] = True
                payload["source_files"].append(csv_name)
                break
            except Exception:
                pass

    for json_name in ("evaluation_report.json", "evaluation_results.json"):
        json_path = eval_dir / json_name
        if json_path.exists():
            try:
                raw_text = json_path.read_text(encoding="utf-8")
                payload["raw_json"] = json.loads(raw_text)
                payload["available"] = True
                payload["source_files"].append(json_name)
                try:
                    payload["report"] = BenchmarkReport.model_validate_json(raw_text)
                except Exception:
                    pass
                break
            except Exception:
                pass

    md_path = eval_dir / "evaluation_report.md"
    if md_path.exists():
        try:
            payload["report_md"] = md_path.read_text(encoding="utf-8")
            payload["available"] = True
            payload["source_files"].append("evaluation_report.md")
        except Exception:
            pass

    return payload


def load_paper_library_safe(parsed_dir: Path, datasets_df: pd.DataFrame) -> pd.DataFrame:
    if not parsed_dir.exists():
        return pd.DataFrame()
    run_counts: dict[str, int] = {}
    if not datasets_df.empty and "paper_id" in datasets_df.columns:
        run_counts = datasets_df["paper_id"].astype(str).value_counts().to_dict()

    rows: list[dict[str, Any]] = []
    for jpath in sorted(parsed_dir.glob("*.json")):
        if jpath.name == "ingestion_manifest.json":
            continue
        try:
            doc = ParsedDocument.model_validate_json(jpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        pid = doc.metadata.paper_id
        rows.append(
            {
                "Paper ID": pid,
                "Title": str(doc.metadata.title).rstrip("*").strip(),
                "DOI": doc.metadata.doi,
                "Year": doc.metadata.publication_year if doc.metadata.publication_year else NOT_REPORTED,
                "Pages": doc.metadata.page_count,
                "Tables": doc.quality.total_tables,
                "Figures": doc.quality.total_figures,
                "Backend": doc.parser_backend,
                "Extracted Runs": int(run_counts.get(pid, 0)),
            }
        )
    return pd.DataFrame(rows)


def load_preset_questions_safe(gt_path: Path) -> list[str]:
    if gt_path.exists():
        try:
            raw = json.loads(gt_path.read_text(encoding="utf-8"))
            qs = [str(item["question"]) for item in raw if item.get("question")]
            if qs:
                return qs
        except Exception:
            pass
    return list(DEFAULT_PRESET_QUESTIONS)


def filter_dataset_with_search(
    df: pd.DataFrame,
    *,
    paper_ids: list[str] | None = None,
    feedstocks: list[str] | None = None,
    pretreatments: list[str] | None = None,
    pretreatment_mode: str = "All",
    active_metals: list[str] | None = None,
    catalysts: list[str] | None = None,
    supports: list[str] | None = None,
    reactors: list[str] | None = None,
    search_text: str = "",
) -> pd.DataFrame:
    """Filter both legacy (`feedstock`, `catalyst`) and 6-category (`feedstock_name`, `catalyst_name`) tables."""
    if df.empty:
        return df.copy()
    mask = pd.Series(True, index=df.index)

    def _apply_any(cols: tuple[str, ...], selected: list[str] | None) -> None:
        nonlocal mask
        if not selected:
            return
        for col in cols:
            if col in df.columns:
                mask &= df[col].fillna(NOT_REPORTED).astype(str).isin(selected)
                return

    _apply_any(("paper_id",), paper_ids)
    _apply_any(("feedstock_name", "feedstock"), feedstocks)
    _apply_any(("pretreatment_technique", "pretreatment"), pretreatments)
    _apply_any(("active_metal",), active_metals)
    _apply_any(("catalyst_name", "catalyst"), catalysts)
    _apply_any(("support_material", "catalyst_support"), supports)
    _apply_any(("reactor_type", "reactor"), reactors)

    if pretreatment_mode != "All" and "pretreatment_applied" in df.columns:
        want = pretreatment_mode == "Pretreated"
        col_bool = df["pretreatment_applied"].astype(str).str.lower().isin({"true", "1", "yes"})
        mask &= col_bool == want

    q = search_text.strip().lower()
    if q:
        row_text = df.astype(str).agg(" ".join, axis=1).str.lower()
        mask &= row_text.str.contains(re.escape(q), na=False)
    return df.loc[mask].copy().reset_index(drop=True)


def extract_numeric_series(df: pd.DataFrame, numeric_col: str, raw_col: str | None = None) -> pd.Series:
    """Return numeric float series preferring normalized column, falling back to first number in raw text."""
    if numeric_col in df.columns:
        nums = pd.to_numeric(df[numeric_col], errors="coerce")
        if raw_col and raw_col in df.columns and nums.isna().any():
            fallback = pd.to_numeric(
                df[raw_col].fillna("").astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0],
                errors="coerce",
            )
            nums = nums.fillna(fallback)
        return nums
    if raw_col and raw_col in df.columns:
        return pd.to_numeric(
            df[raw_col].fillna("").astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0],
            errors="coerce",
        )
    return pd.Series(float("nan"), index=df.index)


def build_basis_grouped_yield_df(
    df: pd.DataFrame,
    *,
    yield_col: str,
    basis_col: str,
    selected_basis: str,
) -> pd.DataFrame:
    """Prepare numeric yield chart rows strictly for ONE matching calculation basis."""
    if df.empty or yield_col not in df.columns or basis_col not in df.columns:
        return pd.DataFrame()
    subset = df[df[basis_col].fillna(NOT_REPORTED).astype(str) == selected_basis].copy()
    if subset.empty:
        return pd.DataFrame()
    subset["yield_numeric"] = extract_numeric_series(subset, yield_col, yield_col)
    subset = subset.dropna(subset=["yield_numeric"])
    if subset.empty:
        return pd.DataFrame()
    id_col = "experiment_id" if "experiment_id" in subset.columns else "run_label"
    cat_col = "catalyst_name" if "catalyst_name" in subset.columns else "catalyst"
    subset["run_display"] = (
        subset.get("paper_id", pd.Series("", index=subset.index)).astype(str).str[:16]
        + " | "
        + subset.get(id_col, pd.Series("", index=subset.index)).astype(str).str.split("_").str[-1]
        + " ("
        + subset.get(cat_col, pd.Series("", index=subset.index)).astype(str)
        + ")"
    )
    return subset


def _unique_sorted(df: pd.DataFrame, col: str) -> list[str]:
    if df.empty or col not in df.columns:
        return []
    vals = {
        str(v).strip()
        for v in df[col].dropna().tolist()
        if str(v).strip() and str(v).strip().lower() not in {"nan", "none"}
    }
    return sorted(vals)


def _merge_unique(*lists: list[str]) -> list[str]:
    out: set[str] = set()
    for lst in lists:
        for item in lst:
            s = str(item).strip()
            if s and s.lower() not in {"nan", "none"}:
                out.add(s)
    return sorted(out)


def _short_exp_id(eid: str) -> str:
    m = re.search(r"(EXP_\d+)$", eid)
    return m.group(1) if m else eid


def _distinct_yield_bases_from_chunks(chunks: list[RetrievedChunk]) -> list[str]:
    seen: list[str] = []
    for ch in chunks:
        yb = str(ch.metadata.get("yield_basis", "")).strip()
        if yb and yb != NOT_REPORTED and yb not in seen:
            seen.append(yb)
    return seen


def _experiment_record_to_flat_kv(rec: ExperimentRecord) -> pd.DataFrame:
    rows = [
        ("Provenance", "experiment_id", rec.experiment_id),
        ("Provenance", "doi", rec.provenance.doi),
        ("Provenance", "page_number", str(rec.provenance.page_number)),
        ("Provenance", "source_element", rec.provenance.source_element),
        ("Provenance", "methods_cross_ref", rec.provenance.methods_cross_ref),
        ("Feedstock", "feedstock_name", rec.biomass_feedstock.feedstock_name),
        ("Feedstock", "feedstock_class", rec.biomass_feedstock.feedstock_class),
        ("Feedstock", "particle_size", rec.biomass_feedstock.particle_size),
        ("Feedstock", "lignin_content_raw", rec.biomass_feedstock.lignin_content_raw),
        ("Feedstock", "lignin_content_wt_pct", display_val(rec.biomass_feedstock.lignin_content_wt_pct)),
        ("Pretreatment", "pretreatment_applied", str(rec.pretreatment.pretreatment_applied)),
        ("Pretreatment", "technique", rec.pretreatment.technique),
        ("Pretreatment", "solvent_or_chemical", rec.pretreatment.solvent_or_chemical),
        ("Catalyst", "catalyst_name", rec.catalyst_properties.catalyst_name),
        ("Catalyst", "active_metal", rec.catalyst_properties.active_metal),
        ("Catalyst", "support_material", rec.catalyst_properties.support_material),
        ("Catalyst", "metal_loading_raw", rec.catalyst_properties.metal_loading_raw),
        ("Catalyst", "acid_cocatalyst_or_additive", rec.catalyst_properties.acid_cocatalyst_or_additive),
        ("Conditions", "temperature (raw → °C)", f"{rec.reaction_conditions.temperature_raw} → {display_val(rec.reaction_conditions.temperature_c)}"),
        ("Conditions", "gas_atmosphere", rec.reaction_conditions.gas_atmosphere),
        ("Conditions", "pressure (raw → MPa)", f"{rec.reaction_conditions.pressure_raw} → {display_val(rec.reaction_conditions.pressure_mpa)}"),
        ("Conditions", "solvent_composition", rec.reaction_conditions.solvent_composition),
        ("Conditions", "reaction_time (raw → h)", f"{rec.reaction_conditions.reaction_time_raw} → {display_val(rec.reaction_conditions.reaction_time_h)}"),
        ("Conditions", "cat:biomass ratio", rec.reaction_conditions.catalyst_to_biomass_ratio_raw),
        ("Reactor", "reactor_type", rec.reactor_configuration.reactor_type),
        ("Reactor", "operating_mode", rec.reactor_configuration.operating_mode),
        ("Reactor", "reactor_volume_raw", rec.reactor_configuration.reactor_volume_raw),
        ("Outcomes", "lignin_oil_yield_raw", rec.experimental_outcomes.lignin_oil_yield_raw),
        ("Outcomes", "monomer_yield_raw", rec.experimental_outcomes.monomer_yield_raw),
        ("Outcomes", "yield_basis", rec.experimental_outcomes.yield_basis),
        ("Outcomes", "product_selectivity_raw", rec.experimental_outcomes.product_selectivity_raw),
        ("Outcomes", "selectivity_basis", rec.experimental_outcomes.selectivity_basis),
        ("Outcomes", "lignin_conversion_pct", display_val(rec.experimental_outcomes.lignin_conversion_pct)),
        ("Outcomes", "delignification_pct", display_val(rec.experimental_outcomes.delignification_pct)),
        ("Outcomes", "carbohydrate_retention", rec.experimental_outcomes.carbohydrate_retention),
    ]
    return pd.DataFrame(rows, columns=["Category", "Field", "Value"])


def _build_dataset_view(df: pd.DataFrame, *, unit_mode: str, category_view: str) -> pd.DataFrame:
    """Build display DataFrame grouped across the 6 categories while keeping `yield_basis` visible."""
    use_norm = unit_mode.startswith("Normalized")

    def _col_or_nr(name: str) -> pd.Series:
        if name not in df.columns:
            return pd.Series(NOT_REPORTED, index=df.index)
        return df[name].map(display_val)

    def _pair(raw_name: str, norm_name: str, norm_unit: str) -> pd.Series:
        if not use_norm:
            return _col_or_nr(raw_name)
        if norm_name in df.columns:
            return df[norm_name].map(
                lambda v: f"{v} {norm_unit}".strip() if pd.notna(v) and str(v).strip() != "" else NOT_REPORTED
            )
        return _col_or_nr(raw_name)

    cols: dict[str, pd.Series] = {}
    show_all = category_view == "All 6 Categories"

    cols["[ID] experiment_id"] = _col_or_nr("experiment_id")
    cols["[Provenance] paper_id"] = _col_or_nr("paper_id")

    if show_all or category_view == "Feedstock & Pretreatment":
        cols["[Feedstock] feedstock_name"] = _col_or_nr("feedstock_name")
        cols["[Feedstock] class"] = _col_or_nr("feedstock_class")
        cols["[Feedstock] particle_size"] = _col_or_nr("particle_size")
        cols["[Feedstock] lignin_wt%"] = (
            _pair("lignin_content_raw", "lignin_content_wt_pct", "wt%")
        )
        cols["[Pretreatment] applied"] = _col_or_nr("pretreatment_applied")
        cols["[Pretreatment] technique"] = _col_or_nr("pretreatment_technique")
        cols["[Pretreatment] solvent/chem"] = _col_or_nr("pretreatment_solvent_or_chemical")

    if show_all or category_view == "Catalyst & Conditions":
        cols["[Catalyst] catalyst_name"] = _col_or_nr("catalyst_name")
        cols["[Catalyst] active_metal"] = _col_or_nr("active_metal")
        cols["[Catalyst] support"] = _col_or_nr("support_material")
        cols["[Catalyst] loading"] = _pair("metal_loading_raw", "metal_loading_wt_pct", "wt%")
        cols["[Catalyst] additive"] = _col_or_nr("acid_cocatalyst_or_additive")
        cols["[Conditions] temperature"] = _pair("temperature_raw", "temperature_c", "°C")
        cols["[Conditions] gas"] = _col_or_nr("gas_atmosphere")
        cols["[Conditions] pressure"] = _pair("pressure_raw", "pressure_mpa", "MPa")
        cols["[Conditions] solvent"] = _col_or_nr("solvent_composition")
        cols["[Conditions] time"] = _pair("reaction_time_raw", "reaction_time_h", "h")
        cols["[Conditions] cat:biomass"] = _pair("catalyst_to_biomass_ratio_raw", "catalyst_to_biomass_ratio", "g/g")

    if show_all or category_view == "Reactor & Outcomes":
        cols["[Reactor] type"] = _col_or_nr("reactor_type")
        cols["[Reactor] mode"] = _col_or_nr("operating_mode")
        cols["[Reactor] volume"] = _pair("reactor_volume_raw", "reactor_volume_ml", "mL")
        cols["[Outcomes] lignin_oil_yield"] = _pair("lignin_oil_yield_raw", "lignin_oil_yield_val", "")
        cols["[Outcomes] monomer_yield"] = _pair("monomer_yield_raw", "monomer_yield_val", "")
        # Always keep yield_basis visible right beside yield columns
        cols["[Outcomes] yield_basis"] = _col_or_nr("yield_basis")
        cols["[Outcomes] selectivity"] = _col_or_nr("product_selectivity_raw")
        cols["[Outcomes] selectivity_basis"] = _col_or_nr("selectivity_basis")
        cols["[Outcomes] delignification_%"] = _col_or_nr("delignification_pct")
        cols["[Outcomes] lignin_conv_%"] = _col_or_nr("lignin_conversion_pct")
    else:
        # Ensure yield_basis stays visible across every view
        cols["[Outcomes] yield_basis"] = _col_or_nr("yield_basis")

    if show_all or category_view == "Provenance Audit":
        cols["[Provenance] source_element"] = _col_or_nr("source_element")
        cols["[Provenance] page"] = _col_or_nr("page_number")
        cols["[Provenance] doi"] = _col_or_nr("doi")
        cols["[Provenance] grounded"] = _col_or_nr("grounded")
        cols["[Provenance] verbatim_evidence"] = _col_or_nr("verbatim_evidence")

    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# Streamlit UI helpers (imported lazily so pure helpers stay pytest-safe)
# ---------------------------------------------------------------------------
def _inject_styles() -> None:
    import streamlit as st

    st.markdown(
        """
        <style>
        .rcf-cite {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 5px;
            padding: 1px 5px;
            font-size: 0.86em;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            color: #065f46;
        }
        @media (prefers-color-scheme: dark) {
            .rcf-cite {
                color: #6ee7b7;
                background: rgba(16, 185, 129, 0.18);
            }
        }
        .rcf-status-box {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 8px;
            padding: 10px 12px;
            font-size: 0.86rem;
            line-height: 1.5;
        }
        .rcf-prefix-box {
            border-left: 3px solid #2563eb;
            background: rgba(37, 99, 235, 0.06);
            padding: 8px 10px;
            border-radius: 4px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.80rem;
            white-space: pre-wrap;
        }
        .rcf-raw-box {
            border-left: 3px solid #6b7280;
            background: rgba(107, 114, 128, 0.06);
            padding: 8px 10px;
            border-radius: 4px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.80rem;
            white-space: pre-wrap;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_evidence_drawer(
    chunks: list[RetrievedChunk],
    *,
    exp_map: dict[str, ExperimentRecord],
    is_contextual: bool,
    drawer_label: str = "Inspect Evidence & Contextual Enrichment",
) -> None:
    import streamlit as st

    with st.expander(f"🔎 {drawer_label} ({len(chunks)} chunks)", expanded=False):
        if not chunks:
            st.info("No chunks retrieved for this query and filter combination.")
            return
        for rank, ch in enumerate(chunks, start=1):
            pages = (
                f"p. {ch.page_start}"
                if ch.page_start == ch.page_end
                else f"pp. {ch.page_start}-{ch.page_end}"
            )
            source_el = (
                ", ".join(ch.table_labels or ch.figure_labels)
                or ch.canonical_section
            )
            exp_ids = [str(e) for e in (ch.metadata.get("experiment_ids") or [])]
            exp_badge = (
                f"{len(exp_ids)} linked run(s)"
                if exp_ids
                else "No linked EXP_ID"
            )
            st.markdown(
                f"**#{rank} | score `{ch.score:.4f}` (`{ch.retrieval_mode}`) — "
                f"{str(ch.title).rstrip('*').strip()}**  \n"
                f"DOI: `{ch.doi}` · Section: `{ch.canonical_section}` · `{pages}` · "
                f"Source: `{source_el}` · `{exp_badge}`"
            )
            if exp_ids:
                short_list = ", ".join(_short_exp_id(x) for x in exp_ids[:12])
                more = f" (+{len(exp_ids) - 12} more)" if len(exp_ids) > 12 else ""
                st.caption(f"Linked `experiment_ids`: `{short_list}{more}`")

            raw_text = str(ch.metadata.get("raw_chunk_text") or ch.verbatim_text or ch.text)
            ctx_prefix = str(ch.context_header or ch.metadata.get("context_header") or "").strip()

            if is_contextual and ctx_prefix:
                c_left, c_right = st.columns(2)
                with c_left:
                    st.caption("**`contextual_prefix` (Added by Contextual RAG)**")
                    st.markdown(
                        f'<div class="rcf-prefix-box">{html.escape(ctx_prefix)}</div>',
                        unsafe_allow_html=True,
                    )
                with c_right:
                    st.caption("**`raw_text` (Original Chunk Text)**")
                    st.markdown(
                        f'<div class="rcf-raw-box">{html.escape(raw_text)}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("**`raw_text` (Baseline Raw Chunk)**")
                st.markdown(
                    f'<div class="rcf-raw-box">{html.escape(raw_text)}</div>',
                    unsafe_allow_html=True,
                )

            matched_recs = [exp_map[eid] for eid in exp_ids if eid in exp_map]
            if matched_recs:
                with st.expander(
                    f"View {len(matched_recs)} Linked 6-Category ExperimentRecord(s)",
                    expanded=False,
                ):
                    for rec in matched_recs[:8]:
                        st.markdown(
                            f"**`{rec.experiment_id}`** — `{rec.provenance.source_element}` "
                            f"(p. {rec.provenance.page_number}, grounded=`{rec.provenance.grounded}`)"
                        )
                        st.dataframe(
                            _experiment_record_to_flat_kv(rec),
                            width="stretch",
                            hide_index=True,
                            height=240,
                        )
                        with st.expander(f"Raw JSON: {_short_exp_id(rec.experiment_id)}", expanded=False):
                            st.json(rec.model_dump())
                    if len(matched_recs) > 8:
                        st.caption(
                            f"Showing first 8 of {len(matched_recs)} linked runs — "
                            "inspect all runs in **Tab 3: Paper & Experiment Inspector**."
                        )
            st.divider()


def _scroll_qdrant_metadata(store: LocalQdrantStore, collection: str) -> dict[str, Any]:
    """Read lightweight payload metadata from Qdrant (no vectors) for filter options & status."""
    stats: dict[str, Any] = {
        "exists": False,
        "count": 0,
        "paper_ids": set(),
        "feedstock_names": set(),
        "active_metals": set(),
        "catalyst_names": set(),
        "reactor_types": set(),
    }
    if not store.collection_exists(collection):
        return stats
    stats["exists"] = True
    stats["count"] = store.count(collection)
    offset = None
    while True:
        points, offset = store.client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_vectors=False,
            with_payload=[
                "paper_id",
                "feedstock_name",
                "active_metal",
                "catalyst_name",
                "reactor_type",
            ],
        )
        for pt in points:
            pl = pt.payload or {}
            for src_key, dst_key in (
                ("paper_id", "paper_ids"),
                ("feedstock_name", "feedstock_names"),
                ("active_metal", "active_metals"),
                ("catalyst_name", "catalyst_names"),
                ("reactor_type", "reactor_types"),
            ):
                val = str(pl.get(src_key) or "").strip()
                if val and val != NOT_REPORTED:
                    stats[dst_key].add(val)
        if offset is None:
            break
    return stats


def _render_answer_block(
    *,
    heading: str,
    answer_text: str,
    retrieve_s: float,
    rerank_s: float,
    llm_s: float,
    total_s: float,
    provider: str,
    model: str,
    cached: bool,
    chunks: list[RetrievedChunk],
    distinct_bases: list[str],
    basis_warning: str | None,
    exp_map: dict[str, ExperimentRecord],
    is_contextual: bool,
    auto_paper_ids: list[str] | None = None,
    methods_injected: bool = False,
    structured_records_count: int = 0,
    cache_version: str = "",
) -> None:
    import streamlit as st

    cite_count = count_inline_citations(answer_text)
    st.markdown(f"### {heading}")
    k1, k2, k3 = st.columns(3)
    k1.metric("Latency", f"{total_s:.2f} s")
    k2.metric("Inline Citations", cite_count)
    k3.metric("Chunks Used", len(chunks))
    st.caption(
        f"Retrieve: `{retrieve_s:.2f}s` • Rerank: `{rerank_s:.2f}s` • "
        f"LLM: `{llm_s:.2f}s` • Provider: `{provider}` (`{model}`) • Cache: `{cached}`"
    )
    if is_contextual and (auto_paper_ids or methods_injected or structured_records_count or cache_version):
        tags = []
        if auto_paper_ids:
            tags.append(f"Auto-scoped: `{len(auto_paper_ids)}` paper(s)")
        if methods_injected:
            tags.append("MethodsCard: `Yes`")
        if structured_records_count:
            tags.append(f"Structured EXP rows: `{structured_records_count}`")
        if cache_version:
            tags.append(f"Cache key: `{cache_version}`")
        st.caption(" • ".join(tags))
    if len(distinct_bases) == 1:
        st.caption(f"Yield basis in context: `{distinct_bases[0]}`")
    if basis_warning:
        st.warning(f"⚠️ Yield Basis Notice: {basis_warning}")
    elif len(distinct_bases) > 1:
        st.warning(
            "⚠️ Yield Basis Notice: Retrieved chunks span multiple `yield_basis` definitions "
            f"({'; '.join(distinct_bases)}). Never compare numerical yields without stating each basis."
        )

    st.markdown(format_citations_html(answer_text), unsafe_allow_html=True)
    _render_evidence_drawer(chunks, exp_map=exp_map, is_contextual=is_contextual)


# ---------------------------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------------------------
def main() -> None:
    import altair as alt
    import streamlit as st

    settings = get_settings()
    settings.ensure_directories()

    st.set_page_config(
        page_title="RCF Contextual RAG — Research Demo",
        page_icon="🧪",
        layout="wide",
    )
    _inject_styles()

    # -------- Cached Resources (fast reruns) --------
    @st.cache_resource(show_spinner=False)
    def _cached_qdrant_store(qdrant_dir: str) -> LocalQdrantStore:
        return LocalQdrantStore(Path(qdrant_dir))

    def get_store_safe() -> tuple[LocalQdrantStore | None, str | None]:
        try:
            return _cached_qdrant_store(str(settings.resolved_qdrant_path)), None
        except Exception as exc:
            if is_qdrant_lock_error(exc):
                return (
                    None,
                    "Local Qdrant storage (`data/qdrant_db`) is currently locked by another process "
                    "(for example, an active indexing script). Tabs 2–4 remain fully usable; "
                    "wait for indexing to finish and click **Retry Qdrant Connection**.",
                )
            return None, f"Could not open local Qdrant store: `{type(exc).__name__}: {exc}`"

    @st.cache_resource(show_spinner="Loading Qwen/Qwen3-Embedding-0.6B (local)...")
    def get_encoder(model_name: str, device: str) -> BgeM3DenseEncoder:
        return BgeM3DenseEncoder(model_name=model_name, device=device, settings=settings)

    @st.cache_resource(show_spinner="Loading local reranker...")
    def get_reranker(backend: str, flash_model: str, bge_model: str):
        cfg = settings.model_copy(
            update={
                "reranker_backend": backend,
                "reranker_model": flash_model,
                "bge_reranker_model": bge_model,
            }
        )
        return build_reranker(cfg)

    @st.cache_resource(show_spinner=False)
    def get_llm_client(cache_path: str, tier_key: str, force_key: str) -> FreeTierLLMClient:
        forced = None if force_key == "auto" else force_key
        return FreeTierLLMClient(
            settings=settings,
            providers=build_interactive_providers(settings, tier=tier_key, force_provider=forced),
            cache_path=Path(cache_path),
        )

    @st.cache_data(show_spinner=False)
    def cached_dataset(dir_str: str, sig: str) -> tuple[pd.DataFrame, str]:
        return load_dataset_safe(Path(dir_str))

    @st.cache_data(show_spinner=False)
    def cached_records(jsonl_str: str, sig: str) -> list[ExperimentRecord]:
        return load_experiment_records_safe(Path(jsonl_str))

    @st.cache_data(show_spinner=False)
    def cached_methods(extracted_str: str, sig: str) -> dict[str, PaperMethodsCard]:
        return load_methods_cards_safe(Path(extracted_str))

    @st.cache_data(show_spinner=False)
    def cached_eval(eval_str: str, sig: str) -> dict[str, Any]:
        return load_evaluation_safe(Path(eval_str))

    @st.cache_data(show_spinner=False)
    def cached_library(parsed_str: str, sig: str, ds_df: pd.DataFrame) -> pd.DataFrame:
        return load_paper_library_safe(Path(parsed_str), ds_df)

    # -------- Load disk artifacts --------
    extracted_dir = settings.resolved_extracted_dir
    jsonl_path = extracted_dir / "experiments.jsonl"
    ds_dir = (
        extracted_dir
        if (extracted_dir / "experiments_dataset.csv").exists()
        else settings.resolved_extracted_datasets_dir
    )
    ds_sig = _mtime_signature(
        [
            ds_dir / "experiments_dataset.csv",
            ds_dir / "experiments.parquet",
            ds_dir / "experiments.csv",
        ]
    )
    datasets_df, dataset_source = cached_dataset(str(ds_dir), ds_sig)
    exp_records = cached_records(str(jsonl_path), _mtime_signature([jsonl_path]))
    exp_map: dict[str, ExperimentRecord] = {r.experiment_id: r for r in exp_records}

    mc_files = sorted(extracted_dir.glob("*_methods_card.json")) if extracted_dir.exists() else []
    methods_cards = cached_methods(str(extracted_dir), _mtime_signature(mc_files))

    parsed_dir = settings.resolved_parsed_docs_dir
    parsed_files = sorted(parsed_dir.glob("*.json")) if parsed_dir.exists() else []
    library_df = cached_library(str(parsed_dir), _mtime_signature(parsed_files) + "|" + ds_sig, datasets_df)

    eval_dir = settings.resolved_eval_dir
    ev_files = [
        eval_dir / name
        for name in (
            "evaluation_report.json",
            "evaluation_results.json",
            "evaluation_summary.csv",
            "evaluation_report.csv",
            "evaluation_report.md",
        )
    ]
    eval_bundle = cached_eval(str(eval_dir), _mtime_signature(ev_files))

    # Connect Qdrant gracefully
    store, qdrant_err = get_store_safe()
    ctx_stats: dict[str, Any] = {"exists": False, "count": 0, "paper_ids": set(), "feedstock_names": set(), "active_metals": set(), "catalyst_names": set(), "reactor_types": set()}
    conv_stats: dict[str, Any] = {"exists": False, "count": 0, "paper_ids": set()}
    if store is not None:
        try:
            ctx_stats = _scroll_qdrant_metadata(store, CONTEXTUAL_COLLECTION)
            conv_stats = _scroll_qdrant_metadata(store, CONVENTIONAL_COLLECTION)
        except Exception as exc:
            qdrant_err = f"Qdrant read error: `{type(exc).__name__}: {exc}`"

    # Build combined filter options (Qdrant payload + extracted CSV)
    paper_options = _merge_unique(
        list(ctx_stats.get("paper_ids", [])),
        list(conv_stats.get("paper_ids", [])),
        _unique_sorted(datasets_df, "paper_id"),
        _unique_sorted(library_df, "Paper ID"),
    )
    feedstock_options = _merge_unique(
        list(ctx_stats.get("feedstock_names", [])),
        _unique_sorted(datasets_df, "feedstock_name"),
    )
    metal_options = _merge_unique(
        list(ctx_stats.get("active_metals", [])),
        _unique_sorted(datasets_df, "active_metal"),
    )
    catalyst_options = _merge_unique(
        list(ctx_stats.get("catalyst_names", [])),
        _unique_sorted(datasets_df, "catalyst_name"),
    )
    reactor_options = _merge_unique(
        list(ctx_stats.get("reactor_types", [])),
        _unique_sorted(datasets_df, "reactor_type"),
    )

    # -------- Sidebar: Global Controls & 6-Category Metadata Filters --------
    if "qa_query_text" not in st.session_state:
        st.session_state["qa_query_text"] = SAMPLE_QUERIES[0]

    # -------- Left Sidebar: RAG Setup, Model Selection, Failure Scenarios, Filters --------
    active_scenario: dict[str, str] | None = None
    with st.sidebar:
        st.header("RAG Setup")
        rag_mode = st.radio(
            "RAG Mode",
            options=[MODE_CONTEXTUAL, MODE_CONVENTIONAL, MODE_SIDE_BY_SIDE],
            index=0,
        )
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=5)
        use_hybrid = st.toggle("Hybrid Search (Dense + BM25)", value=True)
        use_reranker = st.toggle("Cross-Encoder Reranker", value=True)

        st.divider()
        st.subheader("LLM Model Selection")
        llm_tier_key = "deep"
        endpoint_registry = build_all_provider_endpoints(settings)
        preferred_order = (
            "nvidia_primary",
            "nvidia_secondary",
            "nvidia_fallback",
            "openrouter_nemotron",
        )
        ordered_keys = [k for k in preferred_order if k in endpoint_registry] + [
            k for k in endpoint_registry.keys() if k not in preferred_order
        ]
        force_options = [
            "Auto Failover (kimi-k3.1-pro → glm-5.3-flash → qwen4-35b-a3b → nemotron)"
        ] + [
            f"{name} ({endpoint_registry[name].model})" for name in ordered_keys
        ]
        force_choice = st.selectbox(
            "Choose Model / Provider",
            options=force_options,
            index=0,
            help=(
                "Auto Failover tries kimi-k3.1-pro → glm-5.3-flash → qwen4-35b-a3b → nemotron "
                "(then Gemini fallbacks). Selecting a specific entry pins that single model only."
            ),
        )
        force_provider_key = (
            "auto"
            if force_choice == force_options[0]
            else ordered_keys[force_options.index(force_choice) - 1]
        )
        providers = build_interactive_providers(
            settings,
            tier=llm_tier_key,
            force_provider=(None if force_provider_key == "auto" else force_provider_key),
        )
        readiness = check_provider_readiness(settings)
        llm_chain_label = " → ".join(p.name for p in providers) if providers else "No API key configured"

        st.divider()
        st.subheader("Failure Scenarios (Contextual ✓ vs. Conventional ✗)")
        st.caption("10 queries built to expose Conventional RAG failures.")
        scenario_options = ["— Select a failing query (C1–C10) —"] + [
            f"{i}. {item['title']}"
            for i, item in enumerate(CONTEXTUAL_ADVANTAGE_QUERIES, start=1)
        ]
        selected_scenario_label = st.selectbox(
            "Failure-mode scenario dropdown",
            options=scenario_options,
            index=0,
            key="ctx_adv_scenario_select",
        )
        if selected_scenario_label != scenario_options[0]:
            s_idx = scenario_options.index(selected_scenario_label) - 1
            active_scenario = CONTEXTUAL_ADVANTAGE_QUERIES[s_idx]
            st.caption(f"Scope: `{active_scenario['scope']}`")
            if st.button(
                f"Load {active_scenario['id']} into Query Box",
                key=f"load_ctx_adv_{active_scenario['id']}",
                width="stretch",
            ):
                st.session_state["qa_query_text"] = active_scenario["query"]
                st.rerun()

        st.divider()
        with st.expander("6-Category Metadata Filters", expanded=False):
            st.caption("Wired to `rcf_contextual` Qdrant payloads & Tab 2 explorer.")
            f_papers = st.multiselect("Paper / Source", options=paper_options)
            f_feedstocks = st.multiselect("Biomass Feedstock (`feedstock_name`)", options=feedstock_options)
            f_metals = st.multiselect("Active Metal (`active_metal`)", options=metal_options)
            f_catalysts = st.multiselect("Catalyst (`catalyst_name`)", options=catalyst_options)
            f_pretreat = st.radio(
                "Pretreatment Applied",
                options=["All", "Native Lignin-First", "Pretreated"],
                index=0,
                horizontal=False,
            )
            f_reactors = st.multiselect("Reactor Type (`reactor_type`)", options=reactor_options)

        st.divider()
        st.subheader("System Status")
        indexed_papers = len(set(ctx_stats.get("paper_ids", [])) | set(conv_stats.get("paper_ids", [])))
        parsed_count = len(library_df)
        st.markdown(
            f"""
            <div class="rcf-status-box">
            <b>Qdrant Status:</b> {"🟢 Connected" if store is not None else "🟠 Locked / Offline"}<br>
            <b>Indexed Papers:</b> {indexed_papers} (parsed: {parsed_count})<br>
            <b><code>rcf_contextual</code> chunks:</b> {ctx_stats.get("count", 0)}<br>
            <b><code>rcf_conventional</code> chunks:</b> {conv_stats.get("count", 0)}<br>
            <b>Extracted Experiments:</b> {len(datasets_df)} row(s)<br>
            <b>NVIDIA NIM:</b> {"🟢 Ready" if readiness["nvidia"] else "🔴 Missing Key"}<br>
            <b>Gemini:</b> {"🟢 Ready" if readiness["gemini"] else "🔴 Missing Key"}<br>
            <b>Mistral:</b> {"🟢 Ready" if readiness["mistral"] else "🟠 Missing Key"}<br>
            <b>OpenRouter:</b> {"🟢 Ready" if readiness["openrouter"] else "🟠 Missing Key"}<br>
            <b>Route:</b> <code>{html.escape(llm_chain_label)}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -------- Header --------
    st.title("🧪 RCF Contextual RAG — Scientific Literature Intelligence")
    st.caption(
        f"6-Category Experiment-Level Mapping · Embedding: `{settings.embedding_model}` "
        f"· Qdrant: `{settings.qdrant_path}` · Free-tier LLM: `{llm_chain_label}` "
        "(no Groq, SQLite cached)"
    )
    if qdrant_err:
        col_warn, col_btn = st.columns([5, 1])
        col_warn.warning(f"🔒 {qdrant_err}")
        if col_btn.button("Retry Qdrant Connection", width="stretch"):
            _cached_qdrant_store.clear()
            st.rerun()

    def _build_ctx_filter() -> SearchFilter | None:
        pre_bool: bool | None = None
        if f_pretreat == "Native Lignin-First":
            pre_bool = False
        elif f_pretreat == "Pretreated":
            pre_bool = True
        sf = SearchFilter(
            paper_ids=list(f_papers),
            feedstock_names=list(f_feedstocks),
            active_metals=list(f_metals),
            catalyst_names=list(f_catalysts),
            pretreatment_applied=pre_bool,
            reactor_type_names=list(f_reactors),
        )
        if not sf.to_qdrant_filter():
            return None
        return sf

    def _build_conv_filter() -> SearchFilter | None:
        # rcf_conventional stores raw chunks without 6-category payload keys
        return SearchFilter(paper_ids=list(f_papers)) if f_papers else None

    # -------- 4 Interactive Tabs --------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "💬 Tab 1: Q&A & Side-by-Side Tester",
            "📊 Tab 2: Experiment Dataset Explorer",
            "🔍 Tab 3: Paper & Experiment Inspector",
            "📈 Tab 4: Evaluation Dashboard",
        ]
    )

    # ======================================================================
    # TAB 1: INTERACTIVE Q&A & SIDE-BY-SIDE RAG TESTER
    # ======================================================================
    with tab1:
        st.subheader("One-Click Sample Queries")
        for i, q_txt in enumerate(SAMPLE_QUERIES):
            if st.button(f"Q{i + 1}: {q_txt}", key=f"sample_q_{i}", width="stretch"):
                st.session_state["qa_query_text"] = q_txt

        if active_scenario is not None:
            st.divider()
            st.markdown(f"#### Selected Failure Scenario — `{active_scenario['id']}`: {active_scenario['title']}")
            sc_l, sc_r = st.columns(2)
            with sc_l:
                st.error(f"**✗ Why Conventional RAG fails**\n\n{active_scenario['why_conventional_fails']}")
            with sc_r:
                st.success(f"**✓ Why Contextual RAG works**\n\n{active_scenario['why_contextual_works']}")
            st.caption(
                f"Scope: `{active_scenario['scope']}` · Click **Load {active_scenario['id']} into Query Box** "
                "in the left sidebar to populate the box below."
            )

        st.divider()
        query_input = st.text_area(
            "Ask a custom scientific question:",
            key="qa_query_text",
            height=84,
            placeholder="e.g., Compare lignin oil yield and monomer yield on wheat straw under H2 vs N2...",
        )
        run_btn = st.button("Run Scientific Query", type="primary")

        if any((f_feedstocks, f_metals, f_catalysts, f_reactors, f_pretreat != "All")):
            st.caption(
                "Active 6-category sidebar filters are applied to **Contextual RAG** (`rcf_contextual`). "
                "Only `Paper / Source` filter applies to **Conventional RAG** (`rcf_conventional`)."
            )

        if run_btn and query_input.strip():
            if store is None:
                st.error(qdrant_err or "Local Qdrant database is unavailable.")
            else:
                need_ctx = rag_mode in {MODE_CONTEXTUAL, MODE_SIDE_BY_SIDE}
                need_conv = rag_mode in {MODE_CONVENTIONAL, MODE_SIDE_BY_SIDE}
                ctx_ready = bool(ctx_stats.get("exists")) and ctx_stats.get("count", 0) > 0
                conv_ready = bool(conv_stats.get("exists")) and conv_stats.get("count", 0) > 0

                if need_conv and not conv_ready:
                    st.warning(
                        f"Collection `{CONVENTIONAL_COLLECTION}` is not indexed yet. "
                        "Build it with `python scripts/build_indexes.py --mode conventional` "
                        "or switch RAG Mode to **Contextual RAG (Recommended)**."
                    )
                if need_ctx and not ctx_ready:
                    st.warning(
                        f"Collection `{CONTEXTUAL_COLLECTION}` is not indexed yet. "
                        "Run `python -m scripts.run_contextual_pipeline --paper-match brienza` "
                        "(or `python scripts/build_indexes.py --mode contextual`)."
                    )

                run_ctx = need_ctx and ctx_ready
                run_conv = need_conv and conv_ready

                if run_ctx or run_conv:
                    try:
                        encoder = get_encoder(settings.embedding_model, settings.embedding_device)
                        llm = get_llm_client(str(settings.resolved_llm_cache_path), llm_tier_key, force_provider_key)
                        reranker = (
                            get_reranker(
                                settings.reranker_backend,
                                settings.reranker_model,
                                settings.bge_reranker_model,
                            )
                            if (run_ctx and use_reranker)
                            else None
                        )
                        q_str = query_input.strip()
                        conv_filter = _build_conv_filter()
                        ctx_filter = _build_ctx_filter()

                        def _run_conv():
                            pipe = ConventionalRAGPipeline(
                                settings=settings,
                                store=store,
                                encoder=encoder,
                                llm_client=llm,
                                collection_name=CONVENTIONAL_COLLECTION,
                            )
                            return pipe.answer(
                                q_str,
                                top_k=top_k,
                                search_filter=conv_filter,
                                max_tokens=8192,
                                include_model_in_cache_key=True,
                            )

                        def _run_ctx():
                            pipe = EvidenceGroundedQAPipeline(
                                settings=settings,
                                store=store,
                                encoder=encoder,
                                reranker=reranker,
                                llm_client=llm,
                                collection_name=CONTEXTUAL_COLLECTION,
                            )
                            return pipe.ask(
                                q_str,
                                top_k=top_k,
                                search_filter=ctx_filter,
                                use_hybrid=use_hybrid,
                                use_reranker=use_reranker,
                                max_tokens=8192,
                                include_model_in_cache_key=True,
                            )

                        if rag_mode == MODE_SIDE_BY_SIDE:
                            col_l, col_r = st.columns(2)
                            conv_res, conv_exc = None, None
                            ctx_res, ctx_exc = None, None
                            with col_l:
                                if not run_conv:
                                    st.info("Build `rcf_conventional` to enable side-by-side baseline comparison.")
                                else:
                                    try:
                                        with st.spinner("Running Conventional RAG baseline..."):
                                            conv_res = _run_conv()
                                    except Exception as exc:
                                        conv_exc = exc
                                    if conv_exc is not None:
                                        st.error(f"Conventional RAG error: `{type(conv_exc).__name__}: {conv_exc}`")
                                    elif conv_res is not None:
                                        _render_answer_block(
                                            heading="Conventional RAG (Baseline)",
                                            answer_text=conv_res.answer,
                                            retrieve_s=conv_res.retrieve_s,
                                            rerank_s=conv_res.rerank_s,
                                            llm_s=conv_res.llm_s,
                                            total_s=conv_res.total_s,
                                            provider=conv_res.llm_provider,
                                            model=conv_res.llm_model,
                                            cached=conv_res.llm_cached,
                                            chunks=conv_res.retrieved_chunks,
                                            distinct_bases=_distinct_yield_bases_from_chunks(conv_res.retrieved_chunks),
                                            basis_warning=None,
                                            exp_map=exp_map,
                                            is_contextual=False,
                                        )
                            with col_r:
                                if not run_ctx:
                                    st.info("Build `rcf_contextual` to run Contextual RAG.")
                                else:
                                    # Sequential execution + 2s pause when uncached prevents burst rate limits
                                    if run_conv and (conv_res is None or not conv_res.llm_cached):
                                        with st.spinner("Waiting 2s pause before Contextual RAG to avoid burst rate limits..."):
                                            time.sleep(2.0)
                                    try:
                                        with st.spinner("Running Contextual RAG (Hybrid + Reranked)..."):
                                            ctx_res = _run_ctx()
                                    except Exception as exc:
                                        ctx_exc = exc
                                    if ctx_exc is not None:
                                        st.error(f"Contextual RAG error: `{type(ctx_exc).__name__}: {ctx_exc}`")
                                    elif ctx_res is not None:
                                        _render_answer_block(
                                            heading="Contextual RAG (Recommended)",
                                            answer_text=ctx_res.answer,
                                            retrieve_s=ctx_res.retrieve_s,
                                            rerank_s=ctx_res.rerank_s,
                                            llm_s=ctx_res.llm_s,
                                            total_s=ctx_res.total_s,
                                            provider=ctx_res.llm_provider,
                                            model=ctx_res.llm_model,
                                            cached=ctx_res.llm_cached,
                                            chunks=ctx_res.retrieved_chunks,
                                            distinct_bases=ctx_res.distinct_yield_bases_in_context,
                                            basis_warning=ctx_res.basis_warning,
                                            exp_map=exp_map,
                                            is_contextual=True,
                                            auto_paper_ids=ctx_res.auto_detected_paper_ids,
                                            methods_injected=ctx_res.structured_methods_injected,
                                            structured_records_count=ctx_res.structured_records_count,
                                            cache_version=ctx_res.cache_version,
                                        )
                        elif run_conv:
                            with st.spinner("Running Conventional RAG baseline..."):
                                conv_ans = _run_conv()
                            _render_answer_block(
                                heading="Conventional RAG (Baseline)",
                                answer_text=conv_ans.answer,
                                retrieve_s=conv_ans.retrieve_s,
                                rerank_s=conv_ans.rerank_s,
                                llm_s=conv_ans.llm_s,
                                total_s=conv_ans.total_s,
                                provider=conv_ans.llm_provider,
                                model=conv_ans.llm_model,
                                cached=conv_ans.llm_cached,
                                chunks=conv_ans.retrieved_chunks,
                                distinct_bases=_distinct_yield_bases_from_chunks(conv_ans.retrieved_chunks),
                                basis_warning=None,
                                exp_map=exp_map,
                                is_contextual=False,
                            )
                        elif run_ctx:
                            with st.spinner("Running Contextual RAG (Hybrid + Reranked)..."):
                                ctx_ans = _run_ctx()
                            _render_answer_block(
                                heading="Contextual RAG (Recommended)",
                                answer_text=ctx_ans.answer,
                                retrieve_s=ctx_ans.retrieve_s,
                                rerank_s=ctx_ans.rerank_s,
                                llm_s=ctx_ans.llm_s,
                                total_s=ctx_ans.total_s,
                                provider=ctx_ans.llm_provider,
                                model=ctx_ans.llm_model,
                                cached=ctx_ans.llm_cached,
                                chunks=ctx_ans.retrieved_chunks,
                                distinct_bases=ctx_ans.distinct_yield_bases_in_context,
                                basis_warning=ctx_ans.basis_warning,
                                exp_map=exp_map,
                                is_contextual=True,
                                auto_paper_ids=ctx_ans.auto_detected_paper_ids,
                                methods_injected=ctx_ans.structured_methods_injected,
                                structured_records_count=ctx_ans.structured_records_count,
                                cache_version=ctx_ans.cache_version,
                            )
                    except (NoConfiguredProviderError, AllProvidersFailedError) as exc:
                        st.error(f"LLM Error: {exc}")
                    except Exception as exc:
                        st.error(f"Query failed: `{type(exc).__name__}: {exc}`")

    # ======================================================================
    # TAB 2: EXPERIMENT-LEVEL STRUCTURED DATASET EXPLORER
    # ======================================================================
    with tab2:
        st.subheader("Experiment-Level Structured Dataset Explorer (6 Categories)")
        if datasets_df.empty:
            st.info(
                "No extracted dataset found at `data/extracted/experiments_dataset.csv`. "
                "Run `python -m scripts.run_contextual_pipeline --paper-match brienza` to populate it."
            )
        else:
            st.caption(f"Loaded `{len(datasets_df)}` atomic experimental run(s) from `{dataset_source}`")

            ctl1, ctl2, ctl3 = st.columns([1.4, 1.6, 2.0])
            unit_mode = ctl1.radio(
                "Unit Display",
                options=["Raw Reported Units", "Normalized Units (MPa / °C / h / mL)"],
                horizontal=False,
                key="ds_unit_mode",
            )
            cat_view = ctl2.selectbox(
                "Category Column Group",
                options=[
                    "All 6 Categories",
                    "Feedstock & Pretreatment",
                    "Catalyst & Conditions",
                    "Reactor & Outcomes",
                    "Provenance Audit",
                ],
                key="ds_cat_view",
            )
            ds_search = ctl3.text_input(
                "Free-text search across all fields:",
                key="ds_search_text",
                placeholder="e.g., EtOH, 30 bar, Table 2, H3PO4...",
            )

            filtered_df = filter_dataset_with_search(
                datasets_df,
                paper_ids=list(f_papers),
                feedstocks=list(f_feedstocks),
                active_metals=list(f_metals),
                catalysts=list(f_catalysts),
                pretreatment_mode=f_pretreat,
                reactors=list(f_reactors),
                search_text=ds_search,
            )

            st.caption(f"Showing **{len(filtered_df)}** of **{len(datasets_df)}** extracted runs (sidebar filters applied).")
            view_df = _build_dataset_view(filtered_df, unit_mode=unit_mode, category_view=cat_view)
            st.dataframe(view_df, width="stretch", hide_index=True)

            dl1, dl2, _ = st.columns([1.2, 1.2, 3.6])
            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
            dl1.download_button(
                "⬇️ Download Filtered CSV",
                data=csv_bytes,
                file_name="experiments_filtered.csv",
                mime="text/csv",
                width="stretch",
            )
            if "experiment_id" in filtered_df.columns and exp_map:
                keep_ids = set(filtered_df["experiment_id"].astype(str).tolist())
                jsonl_lines = [
                    exp_map[eid].model_dump_json()
                    for eid in filtered_df["experiment_id"].astype(str).tolist()
                    if eid in exp_map and eid in keep_ids
                ]
                jsonl_bytes = ("\n".join(jsonl_lines) + ("\n" if jsonl_lines else "")).encode("utf-8")
            else:
                jsonl_bytes = (
                    "\n".join(json.dumps(r) for r in filtered_df.to_dict(orient="records"))
                ).encode("utf-8")
            dl2.download_button(
                "⬇️ Download Filtered JSONL",
                data=jsonl_bytes,
                file_name="experiments_filtered.jsonl",
                mime="application/x-ndjson",
                width="stretch",
            )

            st.divider()
            st.markdown("#### Basis-Safe Interactive Comparison Charts")
            st.caption(
                "Incompatible `yield_basis` definitions are **explicitly separated / faceted** "
                "so percentages calculated on different denominators are never silently mixed."
            )

            basis_col = "yield_basis" if "yield_basis" in filtered_df.columns else "monomer_yield_basis"
            bases = [b for b in _unique_sorted(filtered_df, basis_col) if b != NOT_REPORTED]
            selected_basis_opt = st.selectbox(
                "Filter chart by exact `yield_basis` (or facet all reported bases):",
                options=["Facet All Bases Separately"] + bases if bases else ["Not Reported"],
                key="chart_basis_filter",
            )

            plot_df = filtered_df.copy()
            plot_df["temp_num"] = extract_numeric_series(plot_df, "temperature_c", "temperature_raw")
            plot_df["monomer_num"] = extract_numeric_series(plot_df, "monomer_yield_val", "monomer_yield_raw")
            plot_df["delig_num"] = extract_numeric_series(plot_df, "delignification_pct", None)
            plot_df["basis_label"] = plot_df[basis_col].map(display_val) if basis_col in plot_df.columns else NOT_REPORTED
            plot_df["cat_label"] = (
                plot_df["active_metal"].map(display_val)
                + " | "
                + plot_df["catalyst_name"].map(display_val)
                if "active_metal" in plot_df.columns and "catalyst_name" in plot_df.columns
                else plot_df.get("catalyst", pd.Series(NOT_REPORTED, index=plot_df.index)).map(display_val)
            )
            plot_df["feedstock_label"] = (
                plot_df["feedstock_name"].map(display_val)
                if "feedstock_name" in plot_df.columns
                else plot_df.get("feedstock", pd.Series(NOT_REPORTED, index=plot_df.index)).map(display_val)
            )
            if selected_basis_opt not in {"Facet All Bases Separately", "Not Reported"}:
                plot_df = plot_df[plot_df["basis_label"] == selected_basis_opt].copy()

            ch_col1, ch_col2 = st.columns(2)
            with ch_col1:
                st.markdown("**Monomer Yield vs. Temperature (by Active Metal / Catalyst)**")
                m_df = plot_df.dropna(subset=["temp_num", "monomer_num"])
                if m_df.empty:
                    st.info("No numeric Temperature + Monomer Yield pairs available for the current filter.")
                else:
                    tooltip_cols = [
                        c
                        for c in (
                            "experiment_id",
                            "source_element",
                            "feedstock_label",
                            "cat_label",
                            "gas_atmosphere",
                            "pressure_raw",
                            "reaction_time_raw",
                            "monomer_yield_raw",
                            "basis_label",
                        )
                        if c in m_df.columns
                    ]
                    base_chart = (
                        alt.Chart(m_df)
                        .mark_circle(size=120, opacity=0.85)
                        .encode(
                            x=alt.X("temp_num:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
                            y=alt.Y("monomer_num:Q", title="Monomer Yield (value in stated basis)"),
                            color=alt.Color("cat_label:N", title="Active Metal | Catalyst"),
                            shape=alt.Shape("gas_atmosphere:N", title="Gas") if "gas_atmosphere" in m_df.columns else alt.value("circle"),
                            tooltip=tooltip_cols,
                        )
                        .properties(height=280)
                    )
                    if selected_basis_opt == "Facet All Bases Separately" and m_df["basis_label"].nunique() > 1:
                        chart1 = base_chart.properties(width=240).facet(
                            facet=alt.Facet("basis_label:N", title="Yield Basis (Separated)")
                        )
                    else:
                        chart1 = base_chart.properties(
                            title=f"yield_basis: {m_df['basis_label'].iloc[0]}"
                            if m_df["basis_label"].nunique() == 1
                            else "Monomer Yield vs. Temperature"
                        )
                    st.altair_chart(chart1, width="stretch")

            with ch_col2:
                st.markdown("**Delignification % vs. Monomer Yield (by Biomass Feedstock)**")
                d_df = plot_df.dropna(subset=["delig_num", "monomer_num"])
                if d_df.empty:
                    st.info(
                        "Delignification % is `Not Reported` in the currently filtered rows — "
                        "no values are estimated or interpolated."
                    )
                else:
                    tooltip_cols_2 = [
                        c
                        for c in (
                            "experiment_id",
                            "source_element",
                            "feedstock_label",
                            "cat_label",
                            "delignification_pct",
                            "monomer_yield_raw",
                            "basis_label",
                        )
                        if c in d_df.columns
                    ]
                    chart2 = (
                        alt.Chart(d_df)
                        .mark_circle(size=120, opacity=0.85)
                        .encode(
                            x=alt.X("delig_num:Q", title="Delignification (%)"),
                            y=alt.Y("monomer_num:Q", title="Monomer Yield (value in stated basis)"),
                            color=alt.Color("feedstock_label:N", title="Biomass Feedstock"),
                            tooltip=tooltip_cols_2,
                        )
                        .properties(
                            height=280,
                            title=f"yield_basis: {d_df['basis_label'].iloc[0]}"
                            if d_df["basis_label"].nunique() == 1
                            else "Separated by Yield Basis",
                        )
                    )
                    if selected_basis_opt == "Facet All Bases Separately" and d_df["basis_label"].nunique() > 1:
                        chart2 = chart2.properties(width=240).facet(
                            facet=alt.Facet("basis_label:N", title="Yield Basis (Separated)")
                        )
                    st.altair_chart(chart2, width="stretch")

    # ======================================================================
    # TAB 3: PAPER & EXPERIMENT INSPECTOR (TRACEABILITY AUDIT)
    # ======================================================================
    with tab3:
        st.subheader("Paper & Experiment Inspector (Traceability Audit)")
        all_inspect_pids = _merge_unique(
            _unique_sorted(library_df, "Paper ID"),
            list(methods_cards.keys()),
            [r.provenance.paper_id for r in exp_records],
        )
        if not all_inspect_pids:
            st.info("No parsed papers found in `data/parsed/`. Run Module 1 ingestion first.")
        else:
            # Prefer papers that already have extracted runs/methods cards at top of dropdown
            prioritized = sorted(
                all_inspect_pids,
                key=lambda pid: (0 if (pid in methods_cards or any(r.provenance.paper_id == pid for r in exp_records)) else 1, pid),
            )
            selected_pid = st.selectbox(
                "Select an ingested paper to audit:",
                options=prioritized,
                format_func=lambda pid: (
                    f"✅ {pid} ({sum(1 for r in exp_records if r.provenance.paper_id == pid)} runs)"
                    if pid in methods_cards or any(r.provenance.paper_id == pid for r in exp_records)
                    else f"📄 {pid} (parsed only)"
                ),
            )

            if not library_df.empty and selected_pid in library_df["Paper ID"].values:
                row = library_df[library_df["Paper ID"] == selected_pid].iloc[0]
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Year", str(row["Year"]))
                m2.metric("Pages", int(row["Pages"]))
                m3.metric("Tables", int(row["Tables"]))
                m4.metric("Figures", int(row["Figures"]))
                m5.metric("Extracted Runs", int(row["Extracted Runs"]))
                st.markdown(f"**Title:** {row['Title']}  \n**DOI:** `{row['DOI']}` · **Backend:** `{row['Backend']}`")

            st.divider()
            st.markdown("### Pass 1: `PaperMethodsCard`")
            card = methods_cards.get(selected_pid)
            if card is None:
                st.info(
                    f"`PaperMethodsCard` has not been extracted for `{selected_pid}` yet. "
                    "Run `python -m scripts.run_contextual_pipeline --paper-match <keyword>` to extract it."
                )
            else:
                mc1, mc2 = st.columns(2)
                with mc1:
                    st.markdown(
                        f"**Biomass Feedstock:** {card.biomass_feedstock.feedstock_name} "
                        f"(`{card.biomass_feedstock.feedstock_class}`)  \n"
                        f"- Particle size: `{card.biomass_feedstock.particle_size}`  \n"
                        f"- Lignin content: `{card.biomass_feedstock.lignin_content_raw}` "
                        f"(norm: `{display_val(card.biomass_feedstock.lignin_content_wt_pct)}`)  \n"
                        f"- Cellulose / Hemicellulose: `{display_val(card.biomass_feedstock.cellulose_wt_pct)}` / "
                        f"`{display_val(card.biomass_feedstock.hemicellulose_wt_pct)}` · S/G: `{display_val(card.biomass_feedstock.s_g_ratio)}`  \n\n"
                        f"**Pretreatment / Milling:** applied=`{card.pretreatment.pretreatment_applied}`  \n"
                        f"- Technique: `{card.pretreatment.technique}`  \n"
                        f"- Solvent/Chemical: `{card.pretreatment.solvent_or_chemical}`"
                    )
                with mc2:
                    st.markdown(
                        f"**Catalyst:** `{card.catalyst_properties.catalyst_name}` "
                        f"(metal: `{card.catalyst_properties.active_metal}`, "
                        f"support: `{card.catalyst_properties.support_material}`, "
                        f"loading: `{card.catalyst_properties.metal_loading_raw}`)  \n"
                        f"- Preparation: `{card.catalyst_properties.preparation_method}`  \n"
                        f"- Additive (optional/conditional): `{card.catalyst_properties.acid_cocatalyst_or_additive}`  \n\n"
                        f"**Reactor Configuration:** `{card.reactor_configuration.reactor_type}` "
                        f"(`{card.reactor_configuration.operating_mode}`, `{card.reactor_configuration.reactor_volume_raw}`)  \n"
                        f"- Baseline T / P / Gas / t: `{card.baseline_reaction_conditions.temperature_raw}` / "
                        f"`{card.baseline_reaction_conditions.pressure_raw}` / "
                        f"`{card.baseline_reaction_conditions.gas_atmosphere}` / "
                        f"`{card.baseline_reaction_conditions.reaction_time_raw}`"
                    )
                st.markdown(f"**Default Yield Basis:** `{card.default_yield_basis}`")
                st.markdown(f"**Yield Calculation Formula:** `{card.yield_calculation_formula}`")
                st.markdown(f"**Default Selectivity Basis:** `{card.default_selectivity_basis}`")
                if card.methods_verbatim_excerpt and card.methods_verbatim_excerpt != NOT_REPORTED:
                    with st.expander("Methods Verbatim Excerpt"):
                        st.text(card.methods_verbatim_excerpt)

            st.divider()
            st.markdown("### Pass 2: Individual `ExperimentRecord` Audit")
            paper_recs = [r for r in exp_records if r.provenance.paper_id == selected_pid]
            if not paper_recs:
                st.info("No `ExperimentRecord` rows extracted for this paper yet.")
            else:
                st.caption(
                    f"`{len(paper_recs)}` distinct runs preserved — expand any row to verify its "
                    "6-category fields, `source_element`, and verbatim `verbatim_evidence` quote."
                )
                for rec in paper_recs:
                    flag_str = (
                        f"flags={rec.provenance.validation_flags}"
                        if rec.provenance.validation_flags
                        else "0 flags"
                    )
                    title = (
                        f"{_short_exp_id(rec.experiment_id)} | {rec.provenance.source_element} "
                        f"(p. {rec.provenance.page_number}) | {rec.catalyst_properties.catalyst_name} "
                        f"| {rec.reaction_conditions.gas_atmosphere} {rec.reaction_conditions.pressure_raw} "
                        f"| {rec.reaction_conditions.temperature_raw}, {rec.reaction_conditions.reaction_time_raw} "
                        f"| Monomer: {rec.experimental_outcomes.monomer_yield_raw} "
                        f"| {'✅ Grounded' if rec.provenance.grounded else '⚠️ Flagged'} ({flag_str})"
                    )
                    with st.expander(title, expanded=False):
                        st.dataframe(
                            _experiment_record_to_flat_kv(rec),
                            width="stretch",
                            hide_index=True,
                        )
                        st.markdown("**Verbatim Supporting Evidence (`verbatim_evidence`):**")
                        st.markdown(
                            f'<div class="rcf-raw-box">{html.escape(rec.provenance.verbatim_evidence)}</div>',
                            unsafe_allow_html=True,
                        )

    # ======================================================================
    # TAB 4: EVALUATION DASHBOARD (CONVENTIONAL VS. CONTEXTUAL RAG)
    # ======================================================================
    with tab4:
        st.subheader("Evaluation Dashboard: Conventional vs. Contextual RAG")
        if not eval_bundle["available"]:
            st.info(
                "Module 7 evaluation results have not been generated yet.\n\n"
                "Run the benchmark to populate this tab:\n"
                "```bash\npython scripts/run_evaluation.py\n```"
            )
            gt_path = eval_dir / "ground_truth.json"
            if gt_path.exists():
                st.caption(f"Ground-truth file detected at `{gt_path}`.")
        else:
            st.caption(f"Loaded evaluation artifact(s): `{', '.join(eval_bundle['source_files'])}`")
            report: BenchmarkReport | None = eval_bundle["report"]
            summary_df: pd.DataFrame = eval_bundle["summary_df"]
            raw_json: Any = eval_bundle["raw_json"]

            if report is not None and report.aggregate_rows:
                st.warning(report.corpus_note)
                kpi_cols = st.columns(4)
                for i, agg in enumerate(report.aggregate_rows):
                    pct = f" ({agg.pct_delta:+.1f}%)" if agg.pct_delta is not None else ""
                    kpi_cols[i % 4].metric(
                        label=agg.metric_name,
                        value=f"{agg.contextual_mean:.3f}",
                        delta=f"{agg.abs_delta:+.3f}{pct} vs Conv",
                    )

                bar_rows = []
                for agg in report.aggregate_rows:
                    bar_rows.append({"Metric": agg.metric_name, "System": "Conventional RAG", "Score": agg.conventional_mean})
                    bar_rows.append({"Metric": agg.metric_name, "System": "Contextual RAG", "Score": agg.contextual_mean})
                bar_chart = (
                    alt.Chart(pd.DataFrame(bar_rows))
                    .mark_bar()
                    .encode(
                        x=alt.X("Metric:N", sort=None, title="Evaluation Metric"),
                        xOffset="System:N",
                        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("System:N"),
                        tooltip=["Metric", "System", "Score"],
                    )
                    .properties(height=340)
                )
                st.altair_chart(bar_chart, width="stretch")

            if not summary_df.empty:
                st.markdown("#### Per-Question Comparison Table")
                st.dataframe(summary_df, width="stretch", hide_index=True)
            elif isinstance(raw_json, dict) and raw_json.get("summary"):
                st.json(raw_json["summary"])

            if eval_bundle["report_md"]:
                with st.expander("Full Evaluation Report (`evaluation_report.md`)"):
                    st.markdown(eval_bundle["report_md"])


if __name__ == "__main__":
    main()
