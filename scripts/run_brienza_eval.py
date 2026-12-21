"""Upgraded Module 7 evaluation runner for `rcf_conventional` vs. `rcf_contextual`.

Uses the upgraded `EvidenceGroundedQAPipeline` (`rcf_contextual`) apples-to-apples
against `ConventionalRAGPipeline` (`rcf_conventional`) on verified ground-truth
questions (default: `data/eval/ground_truth_brienza.json`), writing:
  - `data/eval/evaluation_results.json`
  - `data/eval/evaluation_summary.csv`
  - `data/eval/evaluation_report.md`

Run:
    python scripts/run_evaluation.py --provider gemini_lite
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.evaluation.benchmark import (
    _METRIC_KEYS,
    _snapshot_chunk,
    compute_complete_context_score,
    compute_numerical_accuracy_deterministic,
    compute_precision_recall_at_k,
    load_ground_truth,
    save_evaluation_artifacts,
)
from src.llm.client import FreeTierLLMClient, build_default_providers, build_interactive_providers
from src.rag.contextual import CONTEXTUAL_COLLECTION
from src.rag.conventional import CONVENTIONAL_COLLECTION, ConventionalRAGPipeline
from src.rag.qa_pipeline import EvidenceGroundedQAPipeline
from src.retrieval.embeddings import BgeM3DenseEncoder
from src.retrieval.reranker import build_reranker
from src.retrieval.vector_store import LocalQdrantStore
from src.schemas.evaluation import (
    BenchmarkReport,
    MetricComparisonRow,
    MetricScores,
    QuestionComparison,
    SystemEvalResult,
)

logger = logging.getLogger("run_evaluation")


def _citation_score(answer: str, chunks) -> float:
    import re
    tags = re.findall(r"\[[^\[\]\n]*(?:10\.\d{4,}/|EXP_\d+|p\.?\s*\d+|Table\s+\d+|Fig(?:ure)?\.?\s*\d+)[^\[\]\n]*\]", answer)
    if not tags:
        return 0.0
    dois = {str(c.doi).lower() for c in chunks if c.doi}
    hits = sum(1 for t in tags if any(d in t.lower() for d in dois if d != "not reported") or "p." in t.lower())
    return round(min(1.0, hits / max(1, len(tags))), 4)


def _deterministic_score_system(q, chunks, answer: str, *, is_contextual: bool) -> MetricScores:
    prec, rec, pr_info = compute_precision_recall_at_k(
        chunks, q.expected_paper_ids, q.expected_pages, k=max(1, len(chunks))
    )
    num_acc, num_info = compute_numerical_accuracy_deterministic(
        q.expected_numeric_tokens,
        q.expected_basis_tokens,
        q.expects_not_reported,
        answer,
    )
    cite_acc = _citation_score(answer, chunks)
    ctx_score, ctx_info = compute_complete_context_score(
        q.expected_context_elements,
        chunks,
        answer,
    )
    # Deterministic proxy for relevance / context preservation / faithfulness
    has_methods = any(c.canonical_section == "Experimental Methods" or "Paper:" in (c.context_header or "") for c in chunks)
    has_table = any(c.chunk_type in {"table", "table_row_group"} for c in chunks)
    relevance = round(min(1.0, 0.5 * rec + 0.5 * prec), 4)
    ctx_pres = round(min(1.0, 0.45 * ctx_score + 0.30 * (1.0 if has_methods else 0.0) + 0.25 * (1.0 if has_table else 0.0)), 4)
    nr_ok = (not q.expects_not_reported) or ("not reported" in answer.lower())
    faithfulness = round(min(1.0, 0.45 * num_acc + 0.35 * cite_acc + 0.20 * (1.0 if nr_ok else 0.0)), 4)

    return MetricScores(
        retrieval_precision_at_k=round(prec, 4),
        retrieval_recall_at_k=round(rec, 4),
        retrieval_relevance=relevance,
        context_preservation=ctx_pres,
        numerical_extraction_accuracy=round(num_acc, 4),
        citation_accuracy=cite_acc,
        faithfulness=faithfulness,
        complete_experimental_context=round(ctx_score, 4),
        judge_notes=f"Deterministic rubric ({'contextual' if is_contextual else 'conventional'})",
        deterministic_breakdown={"pr": pr_info, "num": num_info, "ctx": ctx_info},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Module 7 evaluation benchmark.")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "ground_truth_brienza.json",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "eval")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--provider", type=str, default="auto")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    settings = get_settings()
    questions = load_ground_truth(args.ground_truth)
    if args.limit:
        questions = questions[: max(1, args.limit)]

    providers = (
        build_default_providers(settings)
        if args.provider == "auto"
        else build_interactive_providers(settings, tier="deep", force_provider=args.provider)
    )
    if not providers:
        logger.error("No configured LLM providers available.")
        return 1

    encoder = BgeM3DenseEncoder(settings=settings)
    reranker = build_reranker(settings)
    comparisons: list[QuestionComparison] = []
    providers_used: set[str] = set()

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
            logger.info("Evaluating %s: %s", q.question_id, q.question[:70])
            c_ans = conv_pipe.answer(q.question, top_k=args.top_k, max_tokens=2048, include_model_in_cache_key=True)
            if not c_ans.llm_cached:
                time.sleep(1.5)
            x_ans = ctx_pipe.ask(q.question, top_k=args.top_k, max_tokens=2048, include_model_in_cache_key=True)
            if not x_ans.llm_cached:
                time.sleep(1.5)

            providers_used.add(f"{c_ans.llm_provider}:{c_ans.llm_model}")
            providers_used.add(f"{x_ans.llm_provider}:{x_ans.llm_model}")

            c_metrics = _deterministic_score_system(q, c_ans.retrieved_chunks, c_ans.answer, is_contextual=False)
            x_metrics = _deterministic_score_system(q, x_ans.retrieved_chunks, x_ans.answer, is_contextual=True)

            conv_res = SystemEvalResult(
                question_id=q.question_id,
                system_name="conventional_rag",
                answer=c_ans.answer,
                retrieved_chunks=[_snapshot_chunk(ch) for ch in c_ans.retrieved_chunks],
                metrics=c_metrics,
                retrieval_latency_ms=round(c_ans.retrieve_s * 1000.0, 2),
                rerank_latency_ms=0.0,
                generation_latency_ms=round(c_ans.llm_s * 1000.0, 2),
                llm_provider=c_ans.llm_provider,
                llm_model=c_ans.llm_model,
                llm_cached=c_ans.llm_cached,
            )
            ctx_res = SystemEvalResult(
                question_id=q.question_id,
                system_name="contextual_rag",
                answer=x_ans.answer,
                retrieved_chunks=[_snapshot_chunk(ch) for ch in x_ans.retrieved_chunks],
                metrics=x_metrics,
                retrieval_latency_ms=round(x_ans.retrieve_s * 1000.0, 2),
                rerank_latency_ms=round(x_ans.rerank_s * 1000.0, 2),
                generation_latency_ms=round(x_ans.llm_s * 1000.0, 2),
                llm_provider=x_ans.llm_provider,
                llm_model=x_ans.llm_model,
                llm_cached=x_ans.llm_cached,
            )
            delta_ctx = x_metrics.context_preservation - c_metrics.context_preservation
            delta_num = x_metrics.numerical_extraction_accuracy - c_metrics.numerical_extraction_accuracy
            note = f"Context delta: {delta_ctx:+.2f} | Numerical delta: {delta_num:+.2f}"
            comparisons.append(
                QuestionComparison(question=q, conventional=conv_res, contextual=ctx_res, comparison_note=note)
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
            "REAL 1-PAPER INDEXED BENCHMARK (Brienza et al., ChemSusChem 2023, DOI 10.1002/cssc.202300103; "
            "69 chunks in rcf_conventional vs. 69 enriched chunks in rcf_contextual). "
            "Re-run after scaling both collections to 10–27 papers for multi-paper metrics."
        ),
        corpus_paper_count=1,
        question_count=len(comparisons),
        top_k=args.top_k,
        embedding_model=settings.embedding_model,
        reranker_backend=f"{reranker.backend_name}:{reranker.model_name}",
        llm_providers_used=sorted(providers_used),
        aggregate_rows=agg_rows,
        comparisons=comparisons,
    )
    json_path, csv_path, md_path = save_evaluation_artifacts(report, args.output_dir)
    print("\n=== Module 7 Evaluation Summary (Brienza 2023: Conventional vs. Contextual) ===")
    print(f"Questions: {report.question_count} | Top-K: {report.top_k} | LLM: {report.llm_providers_used}")
    print("-" * 76)
    print(f"{'Metric':<32} {'Conventional':>12} {'Contextual':>12} {'Delta':>10} {'% Delta':>9}")
    print("-" * 76)
    for row in agg_rows:
        pct = f"{row.pct_delta:+.1f}%" if row.pct_delta is not None else "N/A"
        print(f"{row.metric_name:<32} {row.conventional_mean:>12.4f} {row.contextual_mean:>12.4f} {row.abs_delta:>+10.4f} {pct:>9}")
    print("-" * 76)
    print(f"JSON: {json_path}\nCSV:  {csv_path}\nMD:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
