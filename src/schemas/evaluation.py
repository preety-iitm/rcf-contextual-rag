"""Pydantic v2 schemas for Module 7: Conventional vs. Contextual RAG Benchmark."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _StrictEvalBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvalQuestion(_StrictEvalBase):
    """One ground-truth evaluation item anchored to verified parsed corpus artifacts."""

    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    category: str = Field(min_length=1)
    expected_paper_ids: list[str] = Field(default_factory=list)
    expected_pages: dict[str, list[int]] = Field(default_factory=dict)
    expected_facts: list[str] = Field(default_factory=list)
    expected_numeric_tokens: list[str] = Field(default_factory=list)
    expected_basis_tokens: list[str] = Field(default_factory=list)
    expected_context_elements: list[str] = Field(default_factory=list)
    expects_not_reported: bool = False
    verified_reference_answer: str = Field(min_length=1)


class RetrievedChunkSnapshot(_StrictEvalBase):
    """Compact provenance snapshot persisted per retrieved chunk in benchmark JSON."""

    chunk_id: str
    paper_id: str
    doi: str
    page_numbers: list[int] = Field(default_factory=list)
    canonical_section: str
    chunk_type: str
    table_labels: list[str] = Field(default_factory=list)
    score: float
    retrieval_mode: str
    text_preview: str


class MetricScores(_StrictEvalBase):
    """All 7 required evaluation metrics (normalized to ``[0.0, 1.0]``)."""

    retrieval_precision_at_k: float = Field(ge=0.0, le=1.0)
    retrieval_recall_at_k: float = Field(ge=0.0, le=1.0)
    retrieval_relevance: float = Field(ge=0.0, le=1.0)
    context_preservation: float = Field(ge=0.0, le=1.0)
    numerical_extraction_accuracy: float = Field(ge=0.0, le=1.0)
    citation_accuracy: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    complete_experimental_context: float = Field(ge=0.0, le=1.0)
    judge_notes: str = ""
    deterministic_breakdown: dict[str, Any] = Field(default_factory=dict)


class SystemEvalResult(_StrictEvalBase):
    """Evaluation output for one RAG system on one benchmark question."""

    question_id: str
    system_name: Literal["conventional_rag", "contextual_rag"]
    answer: str
    retrieved_chunks: list[RetrievedChunkSnapshot] = Field(default_factory=list)
    metrics: MetricScores
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0)
    rerank_latency_ms: float = Field(default=0.0, ge=0.0)
    generation_latency_ms: float = Field(default=0.0, ge=0.0)
    llm_provider: str = "none"
    llm_model: str = "none"
    llm_cached: bool = False
    judge_cached: bool = False
    error: str | None = None


class QuestionComparison(_StrictEvalBase):
    """Paired side-by-side result for one benchmark question."""

    question: EvalQuestion
    conventional: SystemEvalResult
    contextual: SystemEvalResult
    comparison_note: str = ""


class MetricComparisonRow(_StrictEvalBase):
    """Executive aggregate comparison row for one metric."""

    metric_name: str
    conventional_mean: float
    contextual_mean: float
    abs_delta: float
    pct_delta: float | None = None


class BenchmarkReport(_StrictEvalBase):
    """Full Module 7 benchmark artifact persisted as ``evaluation_results.json``."""

    schema_version: str = "1.0.0"
    generated_at_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    corpus_note: str
    corpus_paper_count: int = Field(ge=0)
    question_count: int = Field(ge=0)
    top_k: int = Field(ge=1)
    embedding_model: str
    reranker_backend: str
    llm_providers_used: list[str] = Field(default_factory=list)
    aggregate_rows: list[MetricComparisonRow] = Field(default_factory=list)
    comparisons: list[QuestionComparison] = Field(default_factory=list)
