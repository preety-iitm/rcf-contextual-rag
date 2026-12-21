"""CLI entry point for Module 7: Conventional vs. Contextual RAG Evaluation Benchmark.

Examples:
    # 2-question sanity check
    python -m scripts.run_evaluation --limit 2

    # Full 10-question benchmark
    python -m scripts.run_evaluation --top-k 5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.evaluation.benchmark import (
    create_default_benchmark_llm,
    load_ground_truth,
    run_benchmark,
    save_evaluation_artifacts,
)
from src.rag.contextual import CONTEXTUAL_COLLECTION, ContextualHybridIndexer
from src.rag.conventional import CONVENTIONAL_COLLECTION, ConventionalRAGPipeline
from src.rag.qa_engine import ScientificQAEngine
from src.retrieval.embeddings import BgeM3DenseEncoder
from src.retrieval.reranker import build_reranker
from src.retrieval.vector_store import LocalQdrantStore

logger = logging.getLogger("run_evaluation")


def _count_parsed_papers(parsed_dir: Path) -> tuple[int, list[str]]:
    if not parsed_dir.exists():
        return 0, []
    names = sorted(
        p.stem for p in parsed_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".json" and p.name != "ingestion_manifest.json"
    )
    return len(names), names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Run Conventional vs. Contextual RAG evaluation benchmark."
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=settings.resolved_eval_dir / "ground_truth.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.resolved_eval_dir,
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Run only first N questions (sanity check).")
    parser.add_argument("--no-llm-judge", action="store_true", help="Use deterministic scores only.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    settings = get_settings()
    gt_path = args.ground_truth if args.ground_truth.is_absolute() else args.ground_truth.resolve()
    output_dir = args.output_dir if args.output_dir.is_absolute() else args.output_dir.resolve()
    if not gt_path.exists():
        logger.error("Ground-truth file not found: %s", gt_path)
        return 1

    questions = load_ground_truth(gt_path)
    if args.limit is not None:
        questions = questions[: max(1, args.limit)]

    paper_count, paper_ids = _count_parsed_papers(settings.resolved_parsed_docs_dir)
    is_synth = any("synthetic" in pid.lower() for pid in paper_ids)
    corpus_note = (
        f"SYNTHETIC POC CORPUS ({paper_count} synthetic paper: {', '.join(paper_ids)}). "
        "Replace data/raw_papers/ with 10–20 real scientific PDFs and update ground_truth.json for production metrics."
        if is_synth
        else f"Corpus contains {paper_count} parsed paper(s)."
    )

    encoder = BgeM3DenseEncoder(settings=settings)
    reranker = build_reranker(settings)
    with (
        LocalQdrantStore(settings.resolved_qdrant_path) as store,
        create_default_benchmark_llm(settings) as llm,
    ):
        conv_pipe = ConventionalRAGPipeline(
            settings=settings,
            store=store,
            encoder=encoder,
            llm_client=llm,
            collection_name=CONVENTIONAL_COLLECTION,
        )
        ctx_indexer = ContextualHybridIndexer(
            settings=settings,
            store=store,
            encoder=encoder,
            collection_name=CONTEXTUAL_COLLECTION,
        )
        ctx_engine = ScientificQAEngine(
            settings=settings,
            indexer=ctx_indexer,
            reranker=reranker,
            llm_client=llm,
        )
        report = run_benchmark(
            questions,
            conventional_pipeline=conv_pipe,
            contextual_engine=ctx_engine,
            judge_client=llm,
            top_k=args.top_k,
            use_llm_judge=not args.no_llm_judge,
            corpus_note=corpus_note,
            corpus_paper_count=paper_count,
            embedding_model=encoder.model_name,
        )

    json_path, csv_path, md_path = save_evaluation_artifacts(report, output_dir)
    print("\n=== Module 7 Evaluation Summary (Conventional vs. Contextual RAG) ===")
    print(f"Questions: {report.question_count} | Top-K: {report.top_k} | Papers: {report.corpus_paper_count}")
    print("-" * 76)
    print(f"{'Metric':<32} {'Conventional':>12} {'Contextual':>12} {'Delta':>10} {'% Delta':>9}")
    print("-" * 76)
    for row in report.aggregate_rows:
        pct = f"{row.pct_delta:+.1f}%" if row.pct_delta is not None else "N/A"
        print(
            f"{row.metric_name:<32} {row.conventional_mean:>12.4f} "
            f"{row.contextual_mean:>12.4f} {row.abs_delta:>+10.4f} {pct:>9}"
        )
    print("-" * 76)
    print(f"JSON:     {json_path}")
    print(f"CSV:      {csv_path}")
    print(f"Markdown: {md_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
