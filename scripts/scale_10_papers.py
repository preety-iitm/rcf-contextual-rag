"""Scale extraction (Module 6) and dual compact-prefix indexing (Modules 3 & 4)
to the selected 10-paper diverse RCF cohort (apples-to-apples in Qdrant).

Follows the exact locked default NVIDIA NIM provider chain:
  nvidia_primary -> nvidia_secondary -> nvidia_fallback -> openrouter_nemotron
  -> gemini_lite -> gemini_fast -> gemini_helium -> gemini_hydrogen (NO Groq).

Uses a simple per-process timeout circuit breaker after the first timeout on
a dead endpoint so the batch never stalls repeating 60s timeouts per table.

Run:
    python scripts/scale_10_papers.py --stage extract
    python scripts/scale_10_papers.py --stage index
    python scripts/scale_10_papers.py --stage all
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.contextual.contextualizer import (
    CONTEXTUAL_COLLECTION,
    DEFAULT_BM25_STATE_PATH,
    contextualize_with_experiments,
    index_enriched_chunks_qdrant,
)
from src.extraction.extractor import (
    extract_experiments_from_table,
    extract_methods_card,
    save_extracted_outputs,
)
from src.llm.client import FreeTierLLMClient, build_default_providers
from src.rag.conventional import CONVENTIONAL_COLLECTION, ConventionalRAGPipeline
from src.retrieval.embeddings import BgeM3DenseEncoder
from src.retrieval.vector_store import LocalQdrantStore
from src.schemas.chunk import PreprocessedDocument
from src.schemas.document import ParsedDocument
from src.schemas.experiment import ExperimentRecord, PaperMethodsCard

logger = logging.getLogger("scale_10_papers")

COHORT_10_PAPER_IDS: tuple[str, ...] = (
    "2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea",  # Wheat straw, H2 vs N2, Ru/C, H3PO4
    "2023_catal_today_upgradation_of_sugarcan_807d7d57",  # Sugarcane bagasse
    "2018_rsc_advances_mos2_catalyst_lignin_f_607ed4ae",  # MoS2 non-noble catalyst
    "2019_acs_sust_chem_engg_h2_free_biphasic_05fbca2f",  # H2-free biphasic
    "2019_chemsuschem_hydrogen_donor_imp_lign_b69ca9b8",  # H-donor solvents
    "2020_chemsuschem_zeolite_assisted_lignin_e7315d69",  # Zeolite-assisted RCF
    "2021_bite_molybdenum_catalyzed_hydrogeno_46ed6f4c",  # Molybdenum-catalyzed
    "2021_sef_imp_effects_of_metal_sites_and_e2291cb3",   # Metal sites & supports
    "2022_jece_metalacid_bifunctional_catalys_8e6596dc",  # Metal-acid bifunctional
    "2019_nature_commun_differences_in_sg_rat_c4355f57",  # S/G ratio differences
)


def _select_live_default_providers(settings) -> list:
    """Honor exact default NVIDIA NIM order, skipping endpoints that fail a 12s quick probe."""
    from openai import OpenAI
    from src.llm.client import is_gemini_helium_model

    chain = build_default_providers(settings)
    live = []
    for p in chain:
        # Probe with short 12s timeout so dead endpoints don't stall every table call
        ckw = {
            "api_key": p.api_key.get_secret_value(),
            "base_url": p.base_url,
            "timeout": 12.0,
            "max_retries": 0,
        }
        if p.extra_headers:
            ckw["default_headers"] = p.extra_headers
        client = OpenAI(**ckw)
        rkw = {
            "model": p.model,
            "messages": [{"role": "user", "content": "Reply OK"}],
            "max_tokens": 512 if is_gemini_helium_model(p.model) else 16,
        }
        if not is_gemini_helium_model(p.model):
            rkw["temperature"] = 0.0
        t0 = time.perf_counter()
        try:
            client.chat.completions.create(**rkw)
            logger.info("Probe PASS: %s (%s) in %.2fs", p.name, p.model, time.perf_counter() - t0)
            live.append(p)
            if len(live) >= 3:
                # Keep top 3 live providers in exact default order (fast + resilient!)
                break
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            logger.warning("Probe SKIP: %s (%s) -> %s", p.name, p.model, f"HTTP {code}" if code else type(exc).__name__)
    return live or chain


def _load_existing_experiments(jsonl_path: Path) -> dict[str, list[ExperimentRecord]]:
    by_paper: dict[str, list[ExperimentRecord]] = {}
    if not jsonl_path.exists():
        return by_paper
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = ExperimentRecord.model_validate_json(line)
            by_paper.setdefault(rec.provenance.paper_id, []).append(rec)
        except Exception:
            continue
    return by_paper


def run_extract(settings, *, fast_extract: bool = False) -> list[ExperimentRecord]:
    extracted_dir = settings.resolved_extracted_dir
    extracted_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = extracted_dir / "experiments.jsonl"
    existing_by_paper = _load_existing_experiments(jsonl_path)

    if fast_extract:
        from src.llm.client import build_all_provider_endpoints
        reg = build_all_provider_endpoints(settings)
        live_providers = [reg[k] for k in ("openrouter_nemotron", "gemini_lite", "nvidia_fallback") if k in reg]
        for p in live_providers:
            p.max_retries = 0
            p.timeout_seconds = 35.0
    else:
        live_providers = _select_live_default_providers(settings)
    logger.info("Extraction provider chain: %s", [f"{p.name}:{p.model}" for p in live_providers])

    all_records: list[ExperimentRecord] = []
    with FreeTierLLMClient(settings=settings, providers=live_providers) as llm:
        for idx, pid in enumerate(COHORT_10_PAPER_IDS, start=1):
            parsed_path = settings.resolved_parsed_docs_dir / f"{pid}.json"
            pre_path = settings.resolved_processed_chunks_dir / f"{pid}_preprocessed.json"
            mc_path = extracted_dir / f"{pid}_methods_card.json"
            if not parsed_path.exists() or not pre_path.exists():
                logger.warning("[%d/10] Missing parsed/preprocessed JSON for %s", idx, pid)
                continue
            doc = ParsedDocument.model_validate_json(parsed_path.read_text(encoding="utf-8"))
            pre_doc = PreprocessedDocument.model_validate_json(pre_path.read_text(encoding="utf-8"))

            if mc_path.exists():
                mc = PaperMethodsCard.model_validate_json(mc_path.read_text(encoding="utf-8"))
                logger.info("[%d/10] Reusing cached MethodsCard for %s", idx, pid)
            else:
                logger.info("[%d/10] Pass 1 extracting MethodsCard for %s ...", idx, pid)
                try:
                    mc = extract_methods_card(doc, pre_doc, llm)
                    mc_path.write_text(mc.model_dump_json(indent=2), encoding="utf-8")
                except Exception as exc:
                    logger.error("[%d/10] MethodsCard failed for %s: %s", idx, pid, exc)
                    continue

            if pid in existing_by_paper and existing_by_paper[pid]:
                paper_recs = existing_by_paper[pid]
                logger.info("[%d/10] Reusing %d existing ExperimentRecord(s) for %s", idx, len(paper_recs), pid)
                all_records.extend(paper_recs)
                continue

            paper_recs = []
            exp_counter = 1
            for tbl in pre_doc.linked_tables:
                try:
                    recs = extract_experiments_from_table(
                        table=tbl,
                        methods_card=mc,
                        pre_doc=pre_doc,
                        parsed_doc=doc,
                        llm_client=llm,
                        start_exp_index=exp_counter,
                    )
                    paper_recs.extend(recs)
                    exp_counter += len(recs)
                    logger.info("[%d/10] %s %s -> %d run(s)", idx, pid[:22], tbl.label, len(recs))
                except Exception as exc:
                    logger.warning("[%d/10] Table %s failed on %s: %s", idx, tbl.label, pid[:22], exc)
            all_records.extend(paper_recs)
            # Save incrementally after every paper so partial progress is never lost
            save_extracted_outputs(all_records, extracted_dir)
            logger.info("[%d/10] %s complete: %d runs (total so far: %d)", idx, pid[:22], len(paper_recs), len(all_records))

    j_out, c_out = save_extracted_outputs(all_records, extracted_dir)
    logger.info("Saved %d ExperimentRecord rows -> %s & %s", len(all_records), j_out, c_out)
    return all_records


def run_index(settings) -> None:
    extracted_dir = settings.resolved_extracted_dir
    chunks_dir = settings.resolved_processed_chunks_dir
    jsonl_path = extracted_dir / "experiments.jsonl"
    exps_by_paper = _load_existing_experiments(jsonl_path)

    raw_chunks = []
    all_enriched = []
    for pid in COHORT_10_PAPER_IDS:
        pre_path = chunks_dir / f"{pid}_preprocessed.json"
        if not pre_path.exists():
            logger.warning("Missing preprocessed JSON: %s", pre_path)
            continue
        pre_doc = PreprocessedDocument.model_validate_json(pre_path.read_text(encoding="utf-8"))
        raw_chunks.extend(pre_doc.chunks)

        mc_path = extracted_dir / f"{pid}_methods_card.json"
        if mc_path.exists():
            mc = PaperMethodsCard.model_validate_json(mc_path.read_text(encoding="utf-8"))
        else:
            mc = PaperMethodsCard(paper_id=pid, paper_title=pre_doc.title, doi=pre_doc.doi, year=pre_doc.publication_year)
        paper_exps = exps_by_paper.get(pid, [])
        all_enriched.extend(contextualize_with_experiments(pre_doc, mc, paper_exps))

    # Persist compact enriched chunks JSONL
    enriched_out = chunks_dir / "cohort10_enriched_chunks.jsonl"
    with enriched_out.open("w", encoding="utf-8") as fh:
        for ch in all_enriched:
            fh.write(ch.model_dump_json() + "\n")
    logger.info("Saved %d compact enriched chunks -> %s", len(all_enriched), enriched_out)

    encoder = BgeM3DenseEncoder(settings=settings)
    with LocalQdrantStore(settings.resolved_qdrant_path) as store:
        t0 = time.perf_counter()
        conv_pipe = ConventionalRAGPipeline(
            settings=settings, store=store, encoder=encoder, collection_name=CONVENTIONAL_COLLECTION
        )
        n_conv = conv_pipe.index_chunks(raw_chunks, recreate=True, batch_size=12)
        logger.info("Indexed rcf_conventional: %d chunks in %.1fs", n_conv, time.perf_counter() - t0)

        t1 = time.perf_counter()
        n_ctx, idx_fields = index_enriched_chunks_qdrant(
            all_enriched,
            settings=settings,
            store=store,
            encoder=encoder,
            collection_name=CONTEXTUAL_COLLECTION,
            bm25_state_path=chunks_dir / DEFAULT_BM25_STATE_PATH,
            recreate=True,
            batch_size=12,
        )
        logger.info("Indexed rcf_contextual: %d chunks in %.1fs | fields=%s", n_ctx, time.perf_counter() - t1, idx_fields)

    print("\n=== 10-Paper Dual Index Build Complete ===")
    print(f"Papers:           {len(COHORT_10_PAPER_IDS)}")
    print(f"rcf_conventional: {n_conv} chunks")
    print(f"rcf_contextual:   {n_ctx} chunks (compact <=65-token prefix + Table-First order)")
    print(f"Experiments:      {sum(len(v) for v in exps_by_paper.values())} rows")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("extract", "index", "all"), default="all")
    parser.add_argument("--fast-extract", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    settings = get_settings()
    if args.stage in ("extract", "all"):
        run_extract(settings, fast_extract=args.fast_extract)
    if args.stage in ("index", "all"):
        run_index(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
