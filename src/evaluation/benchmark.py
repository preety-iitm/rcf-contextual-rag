"""Module 7: Apples-to-apples Evaluation Benchmark (Conventional vs. Contextual RAG).

Combines deterministic Python metrics (Precision@K, Recall@K, numeric/basis
matching, inline citation grounding, expected experimental context coverage)
with cached free-tier LLM-as-a-judge rubric scoring (Gemini Helium -> Gemini 4
Hydrogen -> OpenRouter Nemotron :free, omitting sampling params for Gemini Helium).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.llm.client import FreeTierLLMClient, build_extraction_providers
from src.rag.conventional import ConventionalRAGPipeline
from src.rag.qa_engine import ScientificQAEngine
from src.retrieval.vector_store import RetrievedChunk
from src.schemas.evaluation import (
    BenchmarkReport,
    EvalQuestion,
    MetricComparisonRow,
    MetricScores,
    QuestionComparison,
    RetrievedChunkSnapshot,
    SystemEvalResult,
)

logger = logging.getLogger(__name__)

_CITATION_TAG_RE = re.compile(
    r"\[([^\[\]|]+)\|([^\[\]|]+)\|[^\[\]|]*p\.?\s*(\d+)(?:\s*[-–]\s*\d+)?[^\[\]]*\]",
    re.IGNORECASE,
)
_NOT_REPORTED_RE = re.compile(
    r"\b(?:not\s+reported|not\s+present|not\s+available|no\s+data|absent|none\s+reported|not\s+found)\b",
    re.IGNORECASE,
)
_METRIC_KEYS: tuple[str, ...] = (
    "retrieval_precision_at_k",
    "retrieval_recall_at_k",
    "retrieval_relevance",
    "context_preservation",
    "numerical_extraction_accuracy",
    "citation_accuracy",
    "faithfulness",
    "complete_experimental_context",
)

_JUDGE_SYSTEM_PROMPT = """You are a strict scientific RAG evaluator for biomass valorization, lignin depolymerization, and reductive catalytic fractionation (RCF).

Score every metric strictly between 0.0 and 1.0:
- retrieval_relevance: Do the retrieved chunks directly contain the evidence needed to answer the research question?
- context_preservation: Do the retrieved chunks preserve linked experimental context (feedstock, pretreatment, catalyst, reaction conditions, outcome, units, and yield basis together without detaching table rows from conditions/footnotes)?
- numerical_accuracy: Do reported numbers, units, and yield/selectivity bases match the reference answer without conflating bases (e.g., wt% KL vs. wt% dry biomass) or inventing missing values? Score high if "Not Reported" is stated accurately for absent data.
- citation_accuracy: Are inline citations [paper_id | DOI | p.X | ref] accurate, complete, and backed by the retrieved chunks?
- faithfulness: Are zero experimental values hallucinated, and are reported values clearly distinguished from interpretations/gaps?

Return ONLY a JSON object with these exact keys."""


class _JudgeRubric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieval_relevance: float = Field(ge=0.0, le=1.0)
    context_preservation: float = Field(ge=0.0, le=1.0)
    numerical_accuracy: float = Field(ge=0.0, le=1.0)
    citation_accuracy: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    judge_notes: str = Field(default="")


def load_ground_truth(path: Path) -> list[EvalQuestion]:
    """Load and validate benchmark ground-truth items from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalQuestion.model_validate(item) for item in raw]


def _snapshot_chunk(ch: RetrievedChunk) -> RetrievedChunkSnapshot:
    return RetrievedChunkSnapshot(
        chunk_id=ch.chunk_id,
        paper_id=ch.paper_id,
        doi=ch.doi,
        page_numbers=list(ch.page_numbers),
        canonical_section=ch.canonical_section,
        chunk_type=ch.chunk_type,
        table_labels=list(ch.table_labels),
        score=round(float(ch.score), 5),
        retrieval_mode=ch.retrieval_mode,
        text_preview=ch.text[:320],
    )


def compute_precision_recall_at_k(
    retrieved: Sequence[RetrievedChunk],
    expected_paper_ids: Sequence[str],
    expected_pages: dict[str, list[int]],
    k: int,
) -> tuple[float, float, dict[str, int]]:
    """Compute deterministic Retrieval Precision@K and Recall@K at ``(paper_id, page)`` granularity."""
    top = list(retrieved[:k])
    if not expected_paper_ids:
        # Absent-paper negative query: no relevant targets exist
        return (1.0 if not top else 0.0), 1.0, {"relevant_retrieved": 0, "total_targets": 0}

    target_pairs: set[tuple[str, int]] = set()
    for pid in expected_paper_ids:
        pages = expected_pages.get(pid, [])
        if pages:
            for pg in pages:
                target_pairs.add((pid, int(pg)))
        else:
            target_pairs.add((pid, -1))  # wildcard page for paper_id

    matched_targets: set[tuple[str, int]] = set()
    relevant_chunks = 0
    for ch in top:
        ch_hit = False
        if (ch.paper_id, -1) in target_pairs:
            matched_targets.add((ch.paper_id, -1))
            ch_hit = True
        for pg in ch.page_numbers:
            if (ch.paper_id, int(pg)) in target_pairs:
                matched_targets.add((ch.paper_id, int(pg)))
                ch_hit = True
        if ch_hit:
            relevant_chunks += 1

    precision = (relevant_chunks / float(len(top))) if top else 0.0
    recall = (len(matched_targets) / float(len(target_pairs))) if target_pairs else 1.0
    return round(precision, 4), round(recall, 4), {
        "relevant_retrieved": relevant_chunks,
        "retrieved_k": len(top),
        "matched_targets": len(matched_targets),
        "total_targets": len(target_pairs),
    }


def compute_numerical_accuracy_deterministic(
    expected_numeric_tokens: Sequence[str],
    expected_basis_tokens: Sequence[str],
    expects_not_reported: bool,
    answer_text: str,
) -> tuple[float, dict[str, Any]]:
    """Verify exact reported numeric tokens, calculation bases, and ``Not Reported`` cues."""
    low = answer_text.lower()
    num_hits = 0
    num_total = len(expected_numeric_tokens)
    for tok in expected_numeric_tokens:
        t_clean = tok.strip().lower()
        # Allow matching "2.0" with "2" or "2.0" cleanly
        if re.search(rf"(?<!\d){re.escape(t_clean)}(?!\d)", low):
            num_hits += 1
        elif t_clean.endswith(".0") and re.search(rf"(?<!\d){re.escape(t_clean[:-2])}(?!\d)", low):
            num_hits += 1

    basis_hits = sum(1 for bt in expected_basis_tokens if bt.lower() in low)
    basis_total = len(expected_basis_tokens)
    nr_present = bool(_NOT_REPORTED_RE.search(answer_text))

    components: list[tuple[float, float]] = []
    if num_total > 0:
        components.append((0.6, num_hits / float(num_total)))
    if basis_total > 0:
        components.append((0.25, basis_hits / float(basis_total)))
    if expects_not_reported:
        components.append((0.35 if num_total == 0 else 0.25, 1.0 if nr_present else 0.0))

    if not components:
        score = 1.0
    else:
        w_sum = sum(w for w, _ in components)
        score = sum(w * v for w, v in components) / w_sum

    return round(score, 4), {
        "numeric_hits": num_hits,
        "numeric_total": num_total,
        "basis_hits": basis_hits,
        "basis_total": basis_total,
        "not_reported_present": nr_present,
    }


def compute_citation_accuracy_deterministic(
    answer_text: str,
    retrieved: Sequence[RetrievedChunk],
    expected_paper_ids: Sequence[str],
    expects_not_reported: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Verify inline ``[paper_id | DOI | p.X | ref]`` citations against retrieved chunks."""
    matches = _CITATION_TAG_RE.findall(answer_text)
    if not matches:
        if expects_not_reported and not expected_paper_ids and _NOT_REPORTED_RE.search(answer_text):
            return 1.0, {"tag_count": 0, "valid_tags": 0, "expected_paper_cited": True}
        return 0.0, {"tag_count": 0, "valid_tags": 0, "expected_paper_cited": False}

    retrieved_by_paper: dict[str, set[int]] = {}
    dois_by_paper: dict[str, str] = {}
    for ch in retrieved:
        retrieved_by_paper.setdefault(ch.paper_id, set()).update(int(p) for p in ch.page_numbers)
        dois_by_paper[ch.paper_id] = ch.doi.lower()

    valid_tags = 0
    cited_papers: set[str] = set()
    for raw_pid, raw_doi, raw_page in matches:
        pid = raw_pid.strip()
        doi_tok = re.sub(r"^doi\s*:\s*", "", raw_doi.strip(), flags=re.I).lower()
        pg = int(raw_page)
        cited_papers.add(pid)
        pages = retrieved_by_paper.get(pid)
        if pages is not None and pg in pages:
            known_doi = dois_by_paper.get(pid, "")
            if not known_doi or known_doi == "not reported" or known_doi in doi_tok or doi_tok in known_doi:
                valid_tags += 1

    tag_ratio = valid_tags / float(len(matches))
    expected_cited = (
        True if not expected_paper_ids else any(ep in cited_papers for ep in expected_paper_ids)
    )
    score = (0.8 * tag_ratio) + (0.2 if expected_cited else 0.0)
    return round(score, 4), {
        "tag_count": len(matches),
        "valid_tags": valid_tags,
        "expected_paper_cited": expected_cited,
    }


def compute_complete_context_score(
    expected_elements: Sequence[str],
    retrieved: Sequence[RetrievedChunk],
    answer_text: str,
) -> tuple[float, dict[str, Any]]:
    """Measure fraction of ``expected_context_elements`` present in evidence + answer."""
    if not expected_elements:
        return 1.0, {"context_hits": 0, "context_total": 0}
    combined = " ".join([*(c.text for c in retrieved), answer_text]).lower()
    hits = 0
    missing: list[str] = []
    for elem in expected_elements:
        if elem.lower() in combined:
            hits += 1
        else:
            missing.append(elem)
    return round(hits / float(len(expected_elements)), 4), {
        "context_hits": hits,
        "context_total": len(expected_elements),
        "missing_elements": missing,
    }


def _heuristic_retrieval_scores(
    q: EvalQuestion,
    retrieved: Sequence[RetrievedChunk],
    precision: float,
    recall: float,
    ctx_score: float,
) -> tuple[float, float, float]:
    """Fallback deterministic estimates when ``use_llm_judge=False`` (offline unit tests)."""
    relevance = round((0.5 * precision) + (0.5 * recall), 4)
    has_header = any(bool(ch.context_header.strip()) for ch in retrieved)
    ctx_pres = round(min(1.0, (0.75 * ctx_score) + (0.25 if has_header else 0.0)), 4)
    faith = 1.0 if retrieved else (1.0 if q.expects_not_reported else 0.0)
    return relevance, ctx_pres, faith


def _run_llm_judge(
    llm_client: FreeTierLLMClient,
    q: EvalQuestion,
    system_name: str,
    answer: str,
    retrieved: Sequence[RetrievedChunk],
    max_tokens: int = 8192,
) -> tuple[_JudgeRubric, bool, str]:
    chunks_txt = "\n\n".join(
        f"[{ch.paper_id} | DOI: {ch.doi} | p.{ch.page_numbers} | {ch.chunk_type} | {ch.canonical_section}]\n"
        f"{ch.text[:900]}"
        for ch in retrieved
    )
    prompt = (
        f"System Under Test: {system_name}\n"
        f"Question ({q.question_id}): {q.question}\n"
        f"Expected Facts: {json.dumps(q.expected_facts)}\n"
        f"Expected Context Elements: {json.dumps(q.expected_context_elements)}\n"
        f"Verified Reference Answer:\n{q.verified_reference_answer}\n\n"
        f"Retrieved Chunks (K={len(retrieved)}):\n{chunks_txt or '[NONE]'}\n\n"
        f"System Answer:\n{answer}\n\n"
        "Return ONLY a JSON object with exact keys: "
        "retrieval_relevance (float 0-1), context_preservation (float 0-1), "
        "numerical_accuracy (float 0-1), citation_accuracy (float 0-1), "
        "faithfulness (float 0-1), judge_notes (string <= 3 sentences)."
    )
    rubric, resp = llm_client.generate_structured(
        prompt=prompt,
        schema=_JudgeRubric,
        system_prompt=_JUDGE_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        prompt_version="eval_judge_v1",
    )
    return rubric, resp.cached, f"{resp.provider}:{resp.model}"


def score_system_output(
    q: EvalQuestion,
    system_name: Literal["conventional_rag", "contextual_rag"],
    answer: str,
    retrieved: Sequence[RetrievedChunk],
    *,
    top_k: int,
    retrieval_latency_ms: float = 0.0,
    rerank_latency_ms: float = 0.0,
    generation_latency_ms: float = 0.0,
    llm_provider: str = "none",
    llm_model: str = "none",
    llm_cached: bool = False,
    judge_client: FreeTierLLMClient | None = None,
    use_llm_judge: bool = True,
) -> SystemEvalResult:
    """Compute all 7 deterministic + optional LLM-judged metrics for one answer."""
    p_at_k, r_at_k, pr_dbg = compute_precision_recall_at_k(
        retrieved, q.expected_paper_ids, q.expected_pages, top_k
    )
    num_det, num_dbg = compute_numerical_accuracy_deterministic(
        q.expected_numeric_tokens,
        q.expected_basis_tokens,
        q.expects_not_reported,
        answer,
    )
    cit_det, cit_dbg = compute_citation_accuracy_deterministic(
        answer, retrieved, q.expected_paper_ids, q.expects_not_reported
    )
    ctx_complete, ctx_dbg = compute_complete_context_score(
        q.expected_context_elements, retrieved, answer
    )

    judge_cached = False
    judge_notes = "Deterministic-only mode (LLM judge disabled)."
    if use_llm_judge and judge_client is not None:
        rubric, judge_cached, _ = _run_llm_judge(
            judge_client, q, system_name, answer, retrieved
        )
        rel_score = rubric.retrieval_relevance
        ctx_pres = rubric.context_preservation
        num_final = round((0.5 * num_det) + (0.5 * rubric.numerical_accuracy), 4)
        cit_final = round((0.5 * cit_det) + (0.5 * rubric.citation_accuracy), 4)
        faith_score = rubric.faithfulness
        judge_notes = rubric.judge_notes
    else:
        rel_score, ctx_pres, faith_score = _heuristic_retrieval_scores(
            q, retrieved, p_at_k, r_at_k, ctx_complete
        )
        num_final = num_det
        cit_final = cit_det

    scores = MetricScores(
        retrieval_precision_at_k=p_at_k,
        retrieval_recall_at_k=r_at_k,
        retrieval_relevance=round(rel_score, 4),
        context_preservation=round(ctx_pres, 4),
        numerical_extraction_accuracy=round(num_final, 4),
        citation_accuracy=round(cit_final, 4),
        faithfulness=round(faith_score, 4),
        complete_experimental_context=ctx_complete,
        judge_notes=judge_notes,
        deterministic_breakdown={
            "pr": pr_dbg,
            "num": num_dbg,
            "cit": cit_dbg,
            "ctx": ctx_dbg,
            "num_det": num_det,
            "cit_det": cit_det,
        },
    )

    return SystemEvalResult(
        question_id=q.question_id,
        system_name=system_name,
        answer=answer,
        retrieved_chunks=[_snapshot_chunk(c) for c in retrieved],
        metrics=scores,
        retrieval_latency_ms=retrieval_latency_ms,
        rerank_latency_ms=rerank_latency_ms,
        generation_latency_ms=generation_latency_ms,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_cached=llm_cached,
        judge_cached=judge_cached,
    )


def build_aggregate_rows(comparisons: Sequence[QuestionComparison]) -> list[MetricComparisonRow]:
    rows: list[MetricComparisonRow] = []
    if not comparisons:
        return rows
    n = float(len(comparisons))
    for key in _METRIC_KEYS:
        conv_mean = sum(getattr(c.conventional.metrics, key) for c in comparisons) / n
        ctx_mean = sum(getattr(c.contextual.metrics, key) for c in comparisons) / n
        delta = ctx_mean - conv_mean
        pct = ((delta / conv_mean) * 100.0) if conv_mean > 0 else None
        rows.append(
            MetricComparisonRow(
                metric_name=key,
                conventional_mean=round(conv_mean, 4),
                contextual_mean=round(ctx_mean, 4),
                abs_delta=round(delta, 4),
                pct_delta=round(pct, 2) if pct is not None else None,
            )
        )
    return rows


def _summarize_question_delta(conv: SystemEvalResult, ctx: SystemEvalResult) -> str:
    wins: list[str] = []
    losses: list[str] = []
    for key in _METRIC_KEYS:
        d = getattr(ctx.metrics, key) - getattr(conv.metrics, key)
        if d >= 0.05:
            wins.append(f"{key} (+{d:.2f})")
        elif d <= -0.05:
            losses.append(f"{key} ({d:.2f})")
    if wins and not losses:
        return "Contextual RAG outperformed on: " + ", ".join(wins)
    if losses and not wins:
        return "Conventional RAG scored higher on: " + ", ".join(losses)
    if wins and losses:
        return f"Mixed — Contextual gains: {', '.join(wins)}; regressions: {', '.join(losses)}"
    return "Comparable performance across all metrics."


def run_benchmark(
    questions: Sequence[EvalQuestion],
    *,
    conventional_pipeline: ConventionalRAGPipeline,
    contextual_engine: ScientificQAEngine,
    judge_client: FreeTierLLMClient | None = None,
    top_k: int = 5,
    use_llm_judge: bool = True,
    corpus_note: str = "",
    corpus_paper_count: int = 0,
    embedding_model: str = "BAAI/bge-m3",
) -> BenchmarkReport:
    """Run Conventional RAG vs. Contextual RAG across ``questions``."""
    comparisons: list[QuestionComparison] = []
    providers_used: set[str] = set()

    for q in questions:
        logger.info("Evaluating %s (%s): %s", q.question_id, q.category, q.question)

        # 1. Conventional RAG baseline
        conv_ans = conventional_pipeline.answer(q.question, top_k=top_k, max_tokens=8192)
        if conv_ans.llm_provider != "none":
            providers_used.add(f"{conv_ans.llm_provider}:{conv_ans.llm_model}")
        conv_res = score_system_output(
            q,
            "conventional_rag",
            conv_ans.answer,
            conv_ans.retrieved_chunks,
            top_k=top_k,
            retrieval_latency_ms=conv_ans.retrieval_latency_ms,
            generation_latency_ms=conv_ans.generation_latency_ms,
            llm_provider=conv_ans.llm_provider,
            llm_model=conv_ans.llm_model,
            llm_cached=conv_ans.llm_cached,
            judge_client=judge_client,
            use_llm_judge=use_llm_judge,
        )

        # 2. Contextual Hybrid + Reranked Scientific QA Engine
        ctx_ans = contextual_engine.ask(q.question, top_k=top_k, max_tokens=8192)
        if ctx_ans.llm_provider != "none":
            providers_used.add(f"{ctx_ans.llm_provider}:{ctx_ans.llm_model}")
        ctx_res = score_system_output(
            q,
            "contextual_rag",
            ctx_ans.answer,
            ctx_ans.retrieved_chunks,
            top_k=top_k,
            retrieval_latency_ms=ctx_ans.retrieval_latency_ms,
            rerank_latency_ms=ctx_ans.rerank_latency_ms,
            generation_latency_ms=ctx_ans.generation_latency_ms,
            llm_provider=ctx_ans.llm_provider,
            llm_model=ctx_ans.llm_model,
            llm_cached=ctx_ans.llm_cached,
            judge_client=judge_client,
            use_llm_judge=use_llm_judge,
        )

        comparisons.append(
            QuestionComparison(
                question=q,
                conventional=conv_res,
                contextual=ctx_res,
                comparison_note=_summarize_question_delta(conv_res, ctx_res),
            )
        )

    aggregate_rows = build_aggregate_rows(comparisons)
    return BenchmarkReport(
        corpus_note=corpus_note,
        corpus_paper_count=corpus_paper_count,
        question_count=len(comparisons),
        top_k=top_k,
        embedding_model=embedding_model,
        reranker_backend=contextual_engine.reranker.backend_name,
        llm_providers_used=sorted(providers_used),
        aggregate_rows=aggregate_rows,
        comparisons=comparisons,
    )


def report_to_summary_dataframe(report: BenchmarkReport) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for comp in report.comparisons:
        row: dict[str, Any] = {
            "question_id": comp.question.question_id,
            "category": comp.question.category,
            "expects_not_reported": comp.question.expects_not_reported,
        }
        for key in _METRIC_KEYS:
            conv_v = getattr(comp.conventional.metrics, key)
            ctx_v = getattr(comp.contextual.metrics, key)
            row[f"conv_{key}"] = conv_v
            row[f"ctx_{key}"] = ctx_v
            row[f"delta_{key}"] = round(ctx_v - conv_v, 4)
        row["comparison_note"] = comp.comparison_note
        rows.append(row)

    if report.aggregate_rows:
        overall: dict[str, Any] = {
            "question_id": "OVERALL_MEAN",
            "category": "aggregate",
            "expects_not_reported": "",
        }
        for agg in report.aggregate_rows:
            overall[f"conv_{agg.metric_name}"] = agg.conventional_mean
            overall[f"ctx_{agg.metric_name}"] = agg.contextual_mean
            overall[f"delta_{agg.metric_name}"] = agg.abs_delta
        overall["comparison_note"] = f"Mean across {report.question_count} questions"
        rows.append(overall)
    return pd.DataFrame(rows)


def render_evaluation_markdown(report: BenchmarkReport) -> str:
    """Render auditable Markdown report comparing Conventional vs. Contextual RAG."""
    lines = [
        "# Evaluation Benchmark Report: Conventional RAG vs. Contextual RAG",
        "",
        f"> **Corpus Note:** {report.corpus_note}",
        "",
        "## Run Metadata",
        f"- **Generated (UTC):** `{report.generated_at_utc.isoformat()}`",
        f"- **Corpus Size:** `{report.corpus_paper_count}` paper(s)",
        f"- **Questions Evaluated:** `{report.question_count}`",
        f"- **Top-K:** `{report.top_k}`",
        f"- **Dense Embedding Model:** `{report.embedding_model}`",
        f"- **Contextual Reranker Backend:** `{report.reranker_backend}`",
        f"- **LLM Providers Used:** `{', '.join(report.llm_providers_used) if report.llm_providers_used else 'none'}`",
        "",
        "## Executive Comparison (All 7 Metrics)",
        "",
        "| Metric | Conventional RAG | Contextual RAG | Abs Delta | % Delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for agg in report.aggregate_rows:
        pct_str = f"{agg.pct_delta:+.2f}%" if agg.pct_delta is not None else "N/A"
        lines.append(
            f"| `{agg.metric_name}` | {agg.conventional_mean:.4f} | "
            f"{agg.contextual_mean:.4f} | {agg.abs_delta:+.4f} | {pct_str} |"
        )

    lines.extend(["", "## Per-Question Breakdown", ""])
    for comp in report.comparisons:
        q = comp.question
        cm = comp.conventional.metrics
        xm = comp.contextual.metrics
        lines.extend(
            [
                f"### {q.question_id} ({q.category})",
                f"**Question:** {q.question}",
                f"**Delta Summary:** {comp.comparison_note}",
                "",
                "| Metric | Conventional | Contextual | Delta |",
                "|---|---:|---:|---:|",
            ]
        )
        for key in _METRIC_KEYS:
            cv = getattr(cm, key)
            xv = getattr(xm, key)
            lines.append(f"| `{key}` | {cv:.4f} | {xv:.4f} | {xv - cv:+.4f} |")
        if cm.judge_notes:
            lines.append(f"\n- **Conventional Judge Note:** {cm.judge_notes}")
        if xm.judge_notes:
            lines.append(f"- **Contextual Judge Note:** {xm.judge_notes}")
        lines.extend(
            [
                f"- **Conventional Answer (excerpt):** {comp.conventional.answer[:400]}",
                f"- **Contextual Answer (excerpt):** {comp.contextual.answer[:400]}",
                "",
            ]
        )

    lines.extend(
        [
            "## Manual Verification Checklist",
            "- Inspect `data/eval/evaluation_results.json` to audit every retrieved chunk ID, DOI, page number, and score.",
            "- Verify `expects_not_reported=true` items confirmed `Not Reported` instead of fabricating absent feedstocks, catalysts, solvents, or temperature series.",
            "- Confirm yield/selectivity basis labels (`wt% on Klason lignin` vs. `wt% on dry biomass`) were never conflated.",
            "- When scaling from 1 paper to 10–20 real PDFs, update `data/eval/ground_truth.json` against the real `data/parsed/` and `data/datasets/experiments.json` files and re-run `python -m scripts.run_evaluation`.",
            "",
        ]
    )
    return "\n".join(lines)


def save_evaluation_artifacts(
    report: BenchmarkReport,
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write ``evaluation_results.json``, ``evaluation_summary.csv``, and ``evaluation_report.md``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "evaluation_results.json"
    csv_path = output_dir / "evaluation_summary.csv"
    md_path = output_dir / "evaluation_report.md"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    df = report_to_summary_dataframe(report)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    md_path.write_text(render_evaluation_markdown(report), encoding="utf-8")
    return json_path, csv_path, md_path


def create_default_benchmark_llm(settings: Settings | None = None) -> FreeTierLLMClient:
    cfg = settings or get_settings()
    return FreeTierLLMClient(settings=cfg, providers=build_extraction_providers(cfg))
