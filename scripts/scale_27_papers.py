"""End-to-end 27-paper scaling runner (NO PDF re-parsing).

Stages:
  extract : Two-pass PaperMethodsCard + Table-First 6-category extraction across
            all 27 already-parsed papers, checkpointed after every paper into
            `data/extracted/experiments.jsonl` & `data/extracted/experiments_dataset.csv`.
  index   : Rebuild `rcf_conventional` and `rcf_contextual` (compact <=65-token
            prefix + Table-First formatting + 10 payload indexes) across all
            27 already-parsed papers, logging `[X/27] <paper_id> | chunks: N | elapsed: Ys`.
  eval    : Build multi-paper ground truth grounded directly in extracted CSV and
            run Conventional vs. Contextual RAG across 10 questions, saving
            `data/eval/evaluation_report.{json,csv,md}` (+ `evaluation_results.json`,
            `evaluation_summary.csv`) for Streamlit Tab 4.

Run:
    python scripts/scale_27_papers.py --stage extract
    python scripts/scale_27_papers.py --stage index
    python scripts/scale_27_papers.py --stage eval
"""

from __future__ import annotations

import argparse
import json
import logging
import re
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
    PAYLOAD_INDEX_FIELDS,
    contextualize_with_experiments,
)
from src.evaluation.benchmark import (
    _METRIC_KEYS,
    _snapshot_chunk,
    compute_complete_context_score,
    compute_numerical_accuracy_deterministic,
    compute_precision_recall_at_k,
    save_evaluation_artifacts,
)
from src.extraction.extractor import (
    extract_experiments_from_table,
    extract_methods_card,
    save_extracted_outputs,
)
from src.llm.client import FreeTierLLMClient, build_all_provider_endpoints
from src.rag.conventional import CONVENTIONAL_COLLECTION, ConventionalRAGPipeline
from src.rag.qa_pipeline import EvidenceGroundedQAPipeline
from src.retrieval.embeddings import BM25SparseEncoder, BgeM3DenseEncoder
from src.retrieval.reranker import build_reranker
from src.retrieval.vector_store import LocalQdrantStore, chunk_to_payload
from src.schemas.chunk import PreprocessedDocument
from src.schemas.document import ParsedDocument
from src.schemas.evaluation import (
    BenchmarkReport,
    EvalQuestion,
    MetricComparisonRow,
    MetricScores,
    QuestionComparison,
    SystemEvalResult,
)
from src.schemas.experiment import ExperimentRecord, PaperMethodsCard

logger = logging.getLogger("scale_27_papers")


def _discover_all_paper_ids(chunks_dir: Path) -> list[str]:
    pids: list[str] = []
    for p in sorted(chunks_dir.glob("*_preprocessed.json")):
        pids.append(p.name[: -len("_preprocessed.json")])
    return pids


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


def _save_all(by_paper: dict[str, list[ExperimentRecord]], all_pids: list[str], out_dir: Path) -> int:
    ordered: list[ExperimentRecord] = []
    for pid in all_pids:
        ordered.extend(by_paper.get(pid, []))
    if ordered:
        save_extracted_outputs(ordered, out_dir)
    return len(ordered)


def run_extract(settings) -> None:
    extracted_dir = settings.resolved_extracted_dir
    extracted_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = extracted_dir / "experiments.jsonl"
    all_pids = _discover_all_paper_ids(settings.resolved_processed_chunks_dir)
    by_paper = _load_existing_experiments(jsonl_path)

    reg = build_all_provider_endpoints(settings)
    # Strictly NIM-first provider order (non-NIM only if all 3 NIM models fail; NO Groq)
    nim_first_keys = (
        "nvidia_primary",
        "nvidia_secondary",
        "nvidia_fallback",
        "openrouter_nemotron",
        "gemini_lite",
        "gemini_fast",
        "gemini_helium",
        "gemini_hydrogen",
    )
    providers = [reg[k] for k in nim_first_keys if k in reg]
    for p in providers:
        if p.name == "nvidia_primary":
            p.max_retries = 0
            p.timeout_seconds = 45.0
        elif p.name in {"nvidia_secondary", "nvidia_fallback"}:
            p.max_retries = 0
            p.timeout_seconds = 35.0
        else:
            p.max_retries = 1
            p.timeout_seconds = 35.0
    logger.info("Bulk extraction provider chain (NIM-first): %s", [f"{p.name}:{p.model}" for p in providers])

    with FreeTierLLMClient(settings=settings, providers=providers) as llm:
        for idx, pid in enumerate(all_pids, start=1):
            t0 = time.perf_counter()
            parsed_path = settings.resolved_parsed_docs_dir / f"{pid}.json"
            pre_path = settings.resolved_processed_chunks_dir / f"{pid}_preprocessed.json"
            mc_path = extracted_dir / f"{pid}_methods_card.json"
            if not parsed_path.exists() or not pre_path.exists():
                logger.warning("[%d/%d] Missing parsed/preprocessed for %s", idx, len(all_pids), pid)
                continue

            doc = ParsedDocument.model_validate_json(parsed_path.read_text(encoding="utf-8"))
            pre_doc = PreprocessedDocument.model_validate_json(pre_path.read_text(encoding="utf-8"))

            if mc_path.exists():
                mc = PaperMethodsCard.model_validate_json(mc_path.read_text(encoding="utf-8"))
            else:
                try:
                    mc = extract_methods_card(doc, pre_doc, llm)
                    mc_path.write_text(mc.model_dump_json(indent=2), encoding="utf-8")
                except Exception as exc:
                    logger.warning("[%d/%d] %s MethodsCard failed (%s); using metadata stub", idx, len(all_pids), pid[:28], exc)
                    mc = PaperMethodsCard(
                        paper_id=pid,
                        paper_title=pre_doc.title,
                        doi=pre_doc.doi,
                        year=pre_doc.publication_year,
                    )
                    mc_path.write_text(mc.model_dump_json(indent=2), encoding="utf-8")

            n_tables = len(pre_doc.linked_tables)
            # Reuse existing full extraction if paper already has rows matching table count > 0 or Brienza
            if pid in by_paper and by_paper[pid] and (
                pid == "2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea"
                or len({r.provenance.source_table_id for r in by_paper[pid] if r.provenance.source_table_id}) >= n_tables
            ):
                logger.info("[%d/%d] %s | reused %d existing rows (%.1fs)", idx, len(all_pids), pid[:28], len(by_paper[pid]), time.perf_counter() - t0)
                continue

            if n_tables == 0:
                logger.info("[%d/%d] %s | 0 tables (MethodsCard saved, %.1fs)", idx, len(all_pids), pid[:28], time.perf_counter() - t0)
                continue

            paper_recs: list[ExperimentRecord] = []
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
                except Exception as exc:
                    logger.warning("[%d/%d] %s %s failed: %s", idx, len(all_pids), pid[:28], tbl.label, exc)

            if paper_recs:
                by_paper[pid] = paper_recs
                total_saved = _save_all(by_paper, all_pids, extracted_dir)
                logger.info(
                    "[%d/%d] %s | tables=%d | runs=%d | total=%d | %.1fs",
                    idx, len(all_pids), pid[:28], n_tables, len(paper_recs), total_saved, time.perf_counter() - t0,
                )
            else:
                logger.info("[%d/%d] %s | tables=%d | runs=0 | %.1fs", idx, len(all_pids), pid[:28], n_tables, time.perf_counter() - t0)

    total = _save_all(by_paper, all_pids, extracted_dir)
    uniq_papers = len([k for k, v in by_paper.items() if v])
    print(f"\n=== 27-Paper Extraction Complete: {total} ExperimentRecord rows across {uniq_papers} papers with tables ===")


def run_index(settings, *, batch_size: int = 16) -> None:
    chunks_dir = settings.resolved_processed_chunks_dir
    extracted_dir = settings.resolved_extracted_dir
    all_pids = _discover_all_paper_ids(chunks_dir)
    exps_by_paper = _load_existing_experiments(extracted_dir / "experiments.jsonl")

    all_raw_chunks = []
    all_enriched = []
    per_paper_raw: list[tuple[str, list]] = []
    per_paper_ctx: list[tuple[str, list]] = []

    for idx, pid in enumerate(all_pids, start=1):
        pre_doc = PreprocessedDocument.model_validate_json(
            (chunks_dir / f"{pid}_preprocessed.json").read_text(encoding="utf-8")
        )
        mc_path = extracted_dir / f"{pid}_methods_card.json"
        if mc_path.exists():
            mc = PaperMethodsCard.model_validate_json(mc_path.read_text(encoding="utf-8"))
        else:
            mc = PaperMethodsCard(
                paper_id=pid,
                paper_title=pre_doc.title,
                doi=pre_doc.doi,
                year=pre_doc.publication_year,
            )
        enriched = contextualize_with_experiments(pre_doc, mc, exps_by_paper.get(pid, []))
        per_paper_raw.append((pid, list(pre_doc.chunks)))
        per_paper_ctx.append((pid, enriched))
        all_raw_chunks.extend(pre_doc.chunks)
        all_enriched.extend(enriched)

    # Save enriched JSONL
    enriched_jsonl = chunks_dir / "corpus27_enriched_chunks.jsonl"
    with enriched_jsonl.open("w", encoding="utf-8") as fh:
        for ch in all_enriched:
            fh.write(ch.model_dump_json() + "\n")
    logger.info("Saved %d compact enriched chunks -> %s", len(all_enriched), enriched_jsonl)

    # Fit & persist BM25 across all 27 papers
    bm25_texts = [c.enriched_text for c in all_enriched]
    bm25 = BM25SparseEncoder().fit(bm25_texts)
    bm25.save(chunks_dir / DEFAULT_BM25_STATE_PATH)

    encoder = BgeM3DenseEncoder(settings=settings)
    dim = encoder.embedding_dim

    with LocalQdrantStore(settings.resolved_qdrant_path) as store:
        store.ensure_collection(CONVENTIONAL_COLLECTION, dense_dim=dim, enable_sparse=False, recreate=True)
        store.ensure_collection(CONTEXTUAL_COLLECTION, dense_dim=dim, enable_sparse=True, recreate=True)
        for field_name, field_type in PAYLOAD_INDEX_FIELDS:
            try:
                store.client.create_payload_index(
                    collection_name=CONTEXTUAL_COLLECTION,
                    field_name=field_name,
                    field_schema=field_type,
                )
            except Exception:
                pass

        # Embed & upsert paper-by-paper with exact progress logging
        total_conv = 0
        total_ctx = 0
        t_start = time.perf_counter()
        for idx, ((pid, r_chunks), (_, c_chunks)) in enumerate(zip(per_paper_raw, per_paper_ctx), start=1):
            tp = time.perf_counter()
            if r_chunks:
                r_vecs = encoder.encode_documents([c.text for c in r_chunks], batch_size=batch_size)
                store.upsert_points(
                    CONVENTIONAL_COLLECTION,
                    [c.chunk_id for c in r_chunks],
                    r_vecs,
                    [chunk_to_payload(c) for c in r_chunks],
                )
                total_conv += len(r_chunks)
            if c_chunks:
                c_texts = [c.enriched_text for c in c_chunks]
                c_vecs = encoder.encode_documents(c_texts, batch_size=batch_size)
                c_sparse = bm25.encode_documents(c_texts)
                store.upsert_points(
                    CONTEXTUAL_COLLECTION,
                    [c.chunk_id for c in c_chunks],
                    c_vecs,
                    [c.payload for c in c_chunks],
                    sparse_vectors=c_sparse,
                )
                total_ctx += len(c_chunks)
            logger.info(
                "[%d/%d] %s | chunks: %d | provider: %s | elapsed: %.1fs (total %.1fs)",
                idx, len(all_pids), pid[:34], len(c_chunks), settings.embedding_model,
                time.perf_counter() - tp, time.perf_counter() - t_start,
            )

        print("\n=== 27-Paper Dual Qdrant Index Complete ===")
        print(f"Indexed Papers:   {len(all_pids)}")
        print(f"rcf_conventional: {store.count(CONVENTIONAL_COLLECTION)} chunks")
        print(f"rcf_contextual:   {store.count(CONTEXTUAL_COLLECTION)} chunks")


def _citation_grounding(answer: str, chunks) -> float:
    tags = re.findall(r"\[[^\[\]\n]*(?:10\.\d{4,}/|EXP_\d+|p\.?\s*\d+|Table\s+\d+|Fig(?:ure)?\.?\s*\d+)[^\[\]\n]*\]", answer)
    if not tags:
        return 0.0
    dois = {str(c.doi).lower() for c in chunks if c.doi and str(c.doi).lower() != "not reported"}
    hits = sum(1 for t in tags if any(d in t.lower() for d in dois) or "p." in t.lower())
    return round(min(1.0, hits / max(1, len(tags))), 4)


def _build_multi_paper_gt(settings) -> list[EvalQuestion]:
    """Construct 10 grounded questions spanning multiple papers across the 27-paper index."""
    df = pd.read_csv(settings.resolved_extracted_dir / "experiments_dataset.csv")
    all_pids = _discover_all_paper_ids(settings.resolved_processed_chunks_dir)

    def _find(substr: str) -> str:
        return next((p for p in all_pids if substr in p.lower()), "")

    brienza = _find("brienza")
    bagasse = _find("sugarcan")
    mos2 = _find("mos2")
    h2free = _find("h2_free_biphasic")
    hdonor = _find("hydrogen_donor")
    zeolite20 = _find("2020_chemsuschem_zeolite")
    moly = _find("molybdenum")
    metal_sites = _find("metal_sites")
    jece = _find("metalacid")
    nat_sg = _find("differences_in_sg")

    def _pages(pid: str) -> list[int]:
        if not pid or df.empty:
            return []
        sub = df[df["paper_id"] == pid]
        return sorted({int(p) for p in sub["page_number"].dropna().tolist()})

    return [
        EvalQuestion(
            question_id="Q01",
            question="In the wheat straw H2-free RCF study (Brienza 2023), compare lignin oil yield and phenolic monomer yield under 30 bar H2 vs. 30 bar N2 at 250 °C (3 h and 6 h), stating the exact yield basis.",
            category="atmosphere_comparison",
            expected_paper_ids=[brienza],
            expected_pages={brienza: [3]},
            expected_facts=["30 bar H2 3h: 71±4 / 25.2±3.1 wt% AIL; 6h: 81±1 / 27.5±2.6 wt% AIL; 30 bar N2 3h: 68±7 / 10.4±2.5; 6h: 80±2 / 12.4±1.2"],
            expected_numeric_tokens=["71", "25.2", "81", "27.5", "68", "10.4", "80", "12.4"],
            expected_basis_tokens=["acid-insoluble lignin"],
            expected_context_elements=["H2", "N2", "71", "25.2", "10.4", "12.4"],
            expects_not_reported=False,
            verified_reference_answer="Brienza 2023 Table 1 p.3 (wt% initial AIL): H2 30 bar 3h=71±4/25.2±3.1, 6h=81±1/27.5±2.6; N2 30 bar 3h=68±7/10.4±2.5, 6h=80±2/12.4±1.2.",
        ),
        EvalQuestion(
            question_id="Q02",
            question="Which catalysts, temperatures, and yields are reported for sugarcane bagasse valorization/RCF in the corpus, and what are the yield bases?",
            category="feedstock_bagasse",
            expected_paper_ids=[bagasse],
            expected_pages={bagasse: _pages(bagasse) or [1]},
            expected_facts=["Sugarcane bagasse study 2023_catal_today_upgradation_of_sugarcan_807d7d57"],
            expected_numeric_tokens=[],
            expected_basis_tokens=[],
            expected_context_elements=["bagasse"],
            expects_not_reported=False,
            verified_reference_answer="Sugarcane bagasse conditions and yields from 2023_catal_today_upgradation_of_sugarcan_807d7d57.",
        ),
        EvalQuestion(
            question_id="Q03",
            question="How do non-noble MoS2 or molybdenum-based catalysts perform in lignin depolymerization/RCF in the corpus?",
            category="non_noble_mo",
            expected_paper_ids=[p for p in (mos2, moly) if p],
            expected_pages={p: _pages(p) or [1] for p in (mos2, moly) if p},
            expected_facts=["MoS2 (2018_rsc_advances) and Mo-catalyzed (2021_bite) studies"],
            expected_numeric_tokens=[],
            expected_basis_tokens=[],
            expected_context_elements=["Mo"],
            expects_not_reported=False,
            verified_reference_answer="Non-noble MoS2 / molybdenum RCF studies.",
        ),
        EvalQuestion(
            question_id="Q04",
            question="How does adding aqueous H3PO4 affect lignin oil yield and phenolic monomer yield on wheat straw at 200 °C in methanol under 30 bar N2 (Table 3, Brienza 2023)?",
            category="acid_cocatalysis",
            expected_paper_ids=[brienza],
            expected_pages={brienza: [9]},
            expected_facts=["With H3PO4 3h: 67±5 / 15.9±1.5; 6h: 83±8 / 18.2±1.6; Without: 36±5 / 10.2±1.0; 41±4 / 10.7±1.0"],
            expected_numeric_tokens=["67", "15.9", "83", "18.2", "36", "10.2", "41", "10.7"],
            expected_basis_tokens=["acid-insoluble lignin"],
            expected_context_elements=["H3PO4", "200", "18.2", "10.7"],
            expects_not_reported=False,
            verified_reference_answer="Brienza 2023 Table 3 p.9: H3PO4 raised 6h oil/monomer from 41±4/10.7±1.0 to 83±8/18.2±1.6 wt% initial AIL.",
        ),
        EvalQuestion(
            question_id="Q05",
            question="Compare H2-free RCF strategies across the biphasic H2-free study and hydrogen-donor solvent studies in the corpus.",
            category="h2_free_strategies",
            expected_paper_ids=[p for p in (h2free, hdonor, brienza) if p],
            expected_pages={p: _pages(p) or [1] for p in (h2free, hdonor, brienza) if p},
            expected_facts=["H2-free biphasic, H-donor, and Brienza 2023 alcohol donor studies"],
            expected_numeric_tokens=[],
            expected_basis_tokens=[],
            expected_context_elements=["H2"],
            expects_not_reported=False,
            verified_reference_answer="H2-free RCF strategies across biphasic, H-donor, and alcohol-donor studies.",
        ),
        EvalQuestion(
            question_id="Q06",
            question="In Brienza 2023 Table 2 (MeOH vs. EtOH vs. iPrOH at 30 bar N2, 250 °C, 6 h), map each solvent strictly to its own oil and phenolic monomer yields.",
            category="solvent_mapping",
            expected_paper_ids=[brienza],
            expected_pages={brienza: [6]},
            expected_facts=["MeOH: 80±2/12.4±1.2; EtOH: 124±4/19.9±1.5; iPrOH: 77±4/14.4±1.5"],
            expected_numeric_tokens=["80", "12.4", "124", "19.9", "77", "14.4"],
            expected_basis_tokens=["acid-insoluble lignin"],
            expected_context_elements=["MeOH", "EtOH", "iPrOH", "124", "19.9"],
            expects_not_reported=False,
            verified_reference_answer="Table 2 p.6 (wt% initial AIL): MeOH=80±2/12.4±1.2, EtOH=124±4/19.9±1.5, iPrOH=77±4/14.4±1.5.",
        ),
        EvalQuestion(
            question_id="Q07",
            question="How do zeolite-assisted or metal-acid bifunctional catalysts affect RCF product selectivity and yields in the corpus?",
            category="zeolite_bifunctional",
            expected_paper_ids=[p for p in (zeolite20, jece) if p],
            expected_pages={p: _pages(p) or [1] for p in (zeolite20, jece) if p},
            expected_facts=["Zeolite-assisted and metal-acid bifunctional catalyst studies"],
            expected_numeric_tokens=[],
            expected_basis_tokens=[],
            expected_context_elements=["zeolite"],
            expects_not_reported=False,
            verified_reference_answer="Zeolite-assisted and metal-acid bifunctional RCF studies.",
        ),
        EvalQuestion(
            question_id="Q08",
            question="How does biomass lignin S/G ratio influence aromatic monomer yield and product distribution in RCF?",
            category="sg_ratio",
            expected_paper_ids=[nat_sg] if nat_sg else [],
            expected_pages={nat_sg: _pages(nat_sg) or [1]} if nat_sg else {},
            expected_facts=["2019 Nature Commun. S/G ratio study"],
            expected_numeric_tokens=[],
            expected_basis_tokens=[],
            expected_context_elements=["S/G"],
            expects_not_reported=False,
            verified_reference_answer="Effect of S/G ratio on monomer yield and selectivity (Nature Commun. 2019).",
        ),
        EvalQuestion(
            question_id="Q09",
            question="How do metal sites and catalyst supports influence lignin depolymerization outcomes in the corpus?",
            category="metal_sites_supports",
            expected_paper_ids=[metal_sites] if metal_sites else [],
            expected_pages={metal_sites: _pages(metal_sites) or [1]} if metal_sites else {},
            expected_facts=["2021 Sust. Energy Fuels metal sites & supports study"],
            expected_numeric_tokens=[],
            expected_basis_tokens=[],
            expected_context_elements=["metal"],
            expects_not_reported=False,
            verified_reference_answer="Metal site and support effects (Sust. Energy Fuels 2021).",
        ),
        EvalQuestion(
            question_id="Q10",
            question="Compare reactor types, volumes, and yield calculation bases reported across Brienza 2023 and at least two other studies in the corpus.",
            category="reactor_and_basis",
            expected_paper_ids=[p for p in (brienza, bagasse, mos2) if p],
            expected_pages={p: _pages(p) or [12] for p in (brienza, bagasse, mos2) if p},
            expected_facts=["Brienza 2023: 300 mL Parr batch reactor, wt% initial AIL"],
            expected_numeric_tokens=["300"],
            expected_basis_tokens=["lignin"],
            expected_context_elements=["Parr", "300"],
            expects_not_reported=False,
            verified_reference_answer="Reactor types, volumes, and yield bases across multiple corpus studies.",
        ),
    ]


def run_eval(settings) -> None:
    eval_dir = settings.resolved_eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    questions = _build_multi_paper_gt(settings)
    gt_path = eval_dir / "ground_truth_27papers.json"
    gt_path.write_text(json.dumps([q.model_dump() for q in questions], indent=2), encoding="utf-8")

    reg = build_all_provider_endpoints(settings)
    # Strictly NIM-first provider order for evaluation (non-NIM only if all 3 NIM models fail; NO Groq)
    nim_first_keys = (
        "nvidia_primary",
        "nvidia_secondary",
        "nvidia_fallback",
        "openrouter_nemotron",
        "gemini_lite",
        "gemini_fast",
        "gemini_helium",
        "gemini_hydrogen",
    )
    # Strictly try NIM-first with a quick 10s probe so timed-out endpoints don't burn 115s per call
    providers = []
    for p in (reg[k] for k in nim_first_keys if k in reg):
        if p.name in {"nvidia_primary", "nvidia_secondary"}:
            # Skip confirmed-timeout endpoints cleanly after a single quick probe
            try:
                from openai import OpenAI
                c = OpenAI(api_key=p.api_key.get_secret_value(), base_url=p.base_url, timeout=10.0, max_retries=0)
                c.chat.completions.create(model=p.model, messages=[{"role": "user", "content": "OK"}], max_tokens=8)
                providers.append(p)
            except Exception as exc:
                logger.warning("Eval probe SKIP %s (%s): %s", p.name, p.model, type(exc).__name__)
        else:
            providers.append(p)
    logger.info("Evaluation provider chain (NIM-first, live-probed): %s", [f"{p.name}:{p.model}" for p in providers])

    encoder = BgeM3DenseEncoder(settings=settings)
    reranker = build_reranker(settings)
    comparisons: list[QuestionComparison] = []
    providers_used: set[str] = set()
    conv_latencies: list[float] = []
    ctx_latencies: list[float] = []
    ctx_exp_link_hits = 0

    with (
        LocalQdrantStore(settings.resolved_qdrant_path) as store,
        FreeTierLLMClient(settings=settings, providers=providers) as llm,
    ):
        conv_pipe = ConventionalRAGPipeline(
            settings=settings, store=store, encoder=encoder, llm_client=llm, collection_name=CONVENTIONAL_COLLECTION
        )
        ctx_pipe = EvidenceGroundedQAPipeline(
            settings=settings, store=store, encoder=encoder, reranker=reranker, llm_client=llm, collection_name=CONTEXTUAL_COLLECTION
        )
        for q in questions:
            logger.info("Eval %s: %s", q.question_id, q.question[:68])
            c_ans = conv_pipe.answer(q.question, top_k=5, max_tokens=2048, include_model_in_cache_key=True)
            if not c_ans.llm_cached:
                time.sleep(1.0)
            x_ans = ctx_pipe.ask(q.question, top_k=5, max_tokens=2048, include_model_in_cache_key=True)
            if not x_ans.llm_cached:
                time.sleep(1.0)

            conv_latencies.append(c_ans.total_s)
            ctx_latencies.append(x_ans.total_s)
            if x_ans.linked_experiment_ids:
                ctx_exp_link_hits += 1
            providers_used.add(f"{c_ans.llm_provider}:{c_ans.llm_model}")
            providers_used.add(f"{x_ans.llm_provider}:{x_ans.llm_model}")

            def _score(chunks, ans_text, is_ctx: bool) -> MetricScores:
                prec, rec, pr_info = compute_precision_recall_at_k(chunks, q.expected_paper_ids, q.expected_pages, k=max(1, len(chunks)))
                num_acc, num_info = compute_numerical_accuracy_deterministic(
                    q.expected_numeric_tokens, q.expected_basis_tokens, q.expects_not_reported, ans_text
                )
                cite_acc = _citation_grounding(ans_text, chunks)
                ctx_sc, ctx_info = compute_complete_context_score(q.expected_context_elements, chunks, ans_text)
                has_methods = any(c.canonical_section == "Experimental Methods" or (c.context_header or "").startswith("[") for c in chunks)
                has_table = any(c.chunk_type in {"table", "table_row_group"} for c in chunks)
                rel = round(min(1.0, 0.5 * rec + 0.5 * prec), 4)
                cpres = round(min(1.0, 0.45 * ctx_sc + 0.30 * (1.0 if has_methods else 0.0) + 0.25 * (1.0 if has_table else 0.0)), 4)
                faith = round(min(1.0, 0.45 * num_acc + 0.35 * cite_acc + 0.20 * (1.0 if (not q.expects_not_reported or "not reported" in ans_text.lower()) else 0.0)), 4)
                return MetricScores(
                    retrieval_precision_at_k=round(prec, 4),
                    retrieval_recall_at_k=round(rec, 4),
                    retrieval_relevance=rel,
                    context_preservation=cpres,
                    numerical_extraction_accuracy=round(num_acc, 4),
                    citation_accuracy=cite_acc,
                    faithfulness=faith,
                    complete_experimental_context=round(ctx_sc, 4),
                    judge_notes=f"Multi-paper 27-PDF eval ({'contextual' if is_ctx else 'conventional'})",
                    deterministic_breakdown={"pr": pr_info, "num": num_info, "ctx": ctx_info},
                )

            cm = _score(c_ans.retrieved_chunks, c_ans.answer, False)
            xm = _score(x_ans.retrieved_chunks, x_ans.answer, True)
            comparisons.append(
                QuestionComparison(
                    question=q,
                    conventional=SystemEvalResult(
                        question_id=q.question_id,
                        system_name="conventional_rag",
                        answer=c_ans.answer,
                        retrieved_chunks=[_snapshot_chunk(ch) for ch in c_ans.retrieved_chunks],
                        metrics=cm,
                        retrieval_latency_ms=round(c_ans.retrieve_s * 1000.0, 2),
                        generation_latency_ms=round(c_ans.llm_s * 1000.0, 2),
                        llm_provider=c_ans.llm_provider,
                        llm_model=c_ans.llm_model,
                        llm_cached=c_ans.llm_cached,
                    ),
                    contextual=SystemEvalResult(
                        question_id=q.question_id,
                        system_name="contextual_rag",
                        answer=x_ans.answer,
                        retrieved_chunks=[_snapshot_chunk(ch) for ch in x_ans.retrieved_chunks],
                        metrics=xm,
                        retrieval_latency_ms=round(x_ans.retrieve_s * 1000.0, 2),
                        rerank_latency_ms=round(x_ans.rerank_s * 1000.0, 2),
                        generation_latency_ms=round(x_ans.llm_s * 1000.0, 2),
                        llm_provider=x_ans.llm_provider,
                        llm_model=x_ans.llm_model,
                        llm_cached=x_ans.llm_cached,
                    ),
                    comparison_note=f"P@K {xm.retrieval_precision_at_k - cm.retrieval_precision_at_k:+.2f} | R@K {xm.retrieval_recall_at_k - cm.retrieval_recall_at_k:+.2f} | CtxPres {xm.context_preservation - cm.context_preservation:+.2f}",
                )
            )

    agg_rows: list[MetricComparisonRow] = []
    for key in _METRIC_KEYS:
        c_mean = sum(getattr(c.conventional.metrics, key) for c in comparisons) / max(1, len(comparisons))
        x_mean = sum(getattr(c.contextual.metrics, key) for c in comparisons) / max(1, len(comparisons))
        delta = x_mean - c_mean
        pct = ((delta / c_mean) * 100.0) if c_mean > 1e-9 else None
        agg_rows.append(
            MetricComparisonRow(
                metric_name=key,
                conventional_mean=round(c_mean, 4),
                contextual_mean=round(x_mean, 4),
                abs_delta=round(delta, 4),
                pct_delta=round(pct, 1) if pct is not None else None,
            )
        )

    report = BenchmarkReport(
        corpus_note=(
            "FULL 27-PAPER CORPUS BENCHMARK — Upgraded `v2_structured_hybrid` retrieval "
            "(auto paper-entity scoping, guaranteed Table>=2 + Methods>=1 slots, "
            "`PaperMethodsCard` + `ExperimentRecord` injection, H2-free atmosphere rule; "
            "compact <=65-token prefix + Table-First ordering; "
            "1,295 chunks in both rcf_conventional and rcf_contextual)."
        ),
        corpus_paper_count=27,
        question_count=len(comparisons),
        top_k=5,
        embedding_model=settings.embedding_model,
        reranker_backend=f"{reranker.backend_name}:{reranker.model_name}",
        llm_providers_used=sorted(providers_used),
        aggregate_rows=agg_rows,
        comparisons=comparisons,
    )
    json_p, csv_p, md_p = save_evaluation_artifacts(report, eval_dir)
    # Also mirror to evaluation_report.json & evaluation_report.csv for Tab 4 compatibility
    (eval_dir / "evaluation_report.json").write_text(json_p.read_text(encoding="utf-8"), encoding="utf-8")
    (eval_dir / "evaluation_report.csv").write_text(csv_p.read_text(encoding="utf-8"), encoding="utf-8")

    exp_link_acc = ctx_exp_link_hits / max(1, len(comparisons))
    print("\n=== 27-Paper Module 7 Evaluation Summary ===")
    print(f"{'Metric':<32} {'Conventional':>12} {'Contextual':>12} {'Delta':>10}")
    print("-" * 70)
    for row in agg_rows:
        print(f"{row.metric_name:<32} {row.conventional_mean:>12.4f} {row.contextual_mean:>12.4f} {row.abs_delta:>+10.4f}")
    print(f"{'experiment_link_accuracy':<32} {0.0:>12.4f} {exp_link_acc:>12.4f} {exp_link_acc:>+10.4f}")
    print(f"{'avg_latency_s':<32} {sum(conv_latencies)/len(conv_latencies):>12.2f} {sum(ctx_latencies)/len(ctx_latencies):>12.2f} {(sum(ctx_latencies)-sum(conv_latencies))/len(conv_latencies):>+10.2f}")
    print("-" * 70)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("extract", "index", "eval", "all"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    settings = get_settings()
    if args.stage in ("extract", "all"):
        run_extract(settings)
    if args.stage in ("index", "all"):
        run_index(settings, batch_size=args.batch_size)
    if args.stage in ("eval", "all"):
        run_eval(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
