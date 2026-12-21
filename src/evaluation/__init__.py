"""Conventional vs. Contextual RAG evaluation benchmark (Module 7)."""

from src.evaluation.benchmark import (
    build_aggregate_rows,
    compute_citation_accuracy_deterministic,
    compute_complete_context_score,
    compute_numerical_accuracy_deterministic,
    compute_precision_recall_at_k,
    create_default_benchmark_llm,
    load_ground_truth,
    render_evaluation_markdown,
    report_to_summary_dataframe,
    run_benchmark,
    save_evaluation_artifacts,
    score_system_output,
)

__all__ = [
    "build_aggregate_rows",
    "compute_citation_accuracy_deterministic",
    "compute_complete_context_score",
    "compute_numerical_accuracy_deterministic",
    "compute_precision_recall_at_k",
    "create_default_benchmark_llm",
    "load_ground_truth",
    "render_evaluation_markdown",
    "report_to_summary_dataframe",
    "run_benchmark",
    "save_evaluation_artifacts",
    "score_system_output",
]
