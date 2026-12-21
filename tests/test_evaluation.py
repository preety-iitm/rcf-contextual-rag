"""Deterministic unit tests for Module 7 evaluation metrics and report generation.

Runs completely offline with zero live LLM calls.
"""

from __future__ import annotations

from pathlib import Path

from src.evaluation.benchmark import (
    build_aggregate_rows,
    compute_citation_accuracy_deterministic,
    compute_complete_context_score,
    compute_numerical_accuracy_deterministic,
    compute_precision_recall_at_k,
    load_ground_truth,
    render_evaluation_markdown,
    report_to_summary_dataframe,
    save_evaluation_artifacts,
    score_system_output,
)
from src.retrieval.vector_store import RetrievedChunk
from src.schemas.evaluation import BenchmarkReport, EvalQuestion, QuestionComparison


def _chunk(
    cid: str,
    paper_id: str,
    pages: list[int],
    text: str,
    *,
    doi: str = "10.1039/D4GC99999X",
    context_header: str = "",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        score=0.8,
        paper_id=paper_id,
        doi=doi,
        canonical_section="Results & Discussion",
        chunk_type="table",
        page_start=min(pages),
        page_end=max(pages),
        page_numbers=pages,
        text=text,
        verbatim_text=text,
        context_header=context_header,
    )


def test_precision_recall_at_k() -> None:
    retrieved = [
        _chunk("c1", "p1", [2], "Table 1 data"),
        _chunk("c2", "p_noise", [4], "unrelated"),
        _chunk("c3", "p1", [1], "Methods data"),
        _chunk("c4", "p1", [3], "extra page"),
    ]
    p, r, dbg = compute_precision_recall_at_k(
        retrieved, ["p1"], {"p1": [1, 2]}, k=4
    )
    assert p == 0.5  # c1 and c3 are relevant out of 4
    assert r == 1.0  # both (p1, 1) and (p1, 2) retrieved
    assert dbg["matched_targets"] == 2

    # Negative query with no expected papers
    p0, r0, _ = compute_precision_recall_at_k([], [], {}, k=5)
    assert p0 == 1.0 and r0 == 1.0


def test_numerical_and_basis_accuracy_deterministic() -> None:
    ans_good = (
        "R1 (Ru/C) gave 44.2 wt% monomers on Klason lignin basis; "
        "R3 delignification was Not Reported."
    )
    score_good, dbg = compute_numerical_accuracy_deterministic(
        ["44.2"], ["klason lignin"], True, ans_good
    )
    assert score_good == 1.0
    assert dbg["numeric_hits"] == 1
    assert dbg["basis_hits"] == 1
    assert dbg["not_reported_present"] is True

    ans_bad = "R1 gave 52.0 wt% monomers and R3 gave 70% delignification."
    score_bad, _ = compute_numerical_accuracy_deterministic(
        ["44.2"], ["klason lignin"], True, ans_bad
    )
    assert score_bad == 0.0


def test_citation_accuracy_and_context_completeness() -> None:
    chunks = [
        _chunk("c1", "p1", [2], "Ru/C birch sawdust 250 C methanol 44.2 wt% KL", context_header="[Context]")
    ]
    ans_ok = "Ru/C yielded 44.2 wt% KL [p1 | 10.1039/D4GC99999X | p.2 | Table 1]."
    c_score, dbg = compute_citation_accuracy_deterministic(ans_ok, chunks, ["p1"])
    assert c_score == 1.0
    assert dbg["valid_tags"] == 1

    # Fabricated paper ID & wrong page fails
    ans_fake = "Yield was 99% [fake_p | 10.9999/FAKE | p.9 | Table 1]."
    c_fake, dbg_fake = compute_citation_accuracy_deterministic(ans_fake, chunks, ["p1"])
    assert c_fake == 0.0
    assert dbg_fake["valid_tags"] == 0

    ctx_s, ctx_dbg = compute_complete_context_score(
        ["Ru/C", "birch sawdust", "250", "methanol", "44.2"],
        chunks,
        ans_ok,
    )
    assert ctx_s == 1.0
    assert ctx_dbg["missing_elements"] == []


def test_report_generation_and_ground_truth_schema(tmp_path: Path) -> None:
    gt_path = Path(__file__).resolve().parent.parent / "data" / "eval" / "ground_truth.json"
    questions = load_ground_truth(gt_path)
    assert len(questions) == 10
    assert any(q.expects_not_reported for q in questions)

    q = EvalQuestion(
        question_id="Q_TEST",
        question="What was Ru/C monomer yield?",
        category="catalyst_comparison",
        expected_paper_ids=["p1"],
        expected_pages={"p1": [2]},
        expected_facts=["44.2 wt% on Klason lignin"],
        expected_numeric_tokens=["44.2"],
        expected_basis_tokens=["klason lignin"],
        expected_context_elements=["Ru/C", "birch sawdust", "44.2"],
        verified_reference_answer="44.2 wt% on Klason lignin.",
    )
    conv_chunks = [_chunk("c_conv", "p1", [2], "Ru/C gave 44.2 wt%")]
    ctx_chunks = [
        _chunk(
            "c_ctx",
            "p1",
            [2],
            "birch sawdust Ru/C gave 44.2 wt% on Klason lignin",
            context_header="[Context] birch sawdust",
        )
    ]
    conv_res = score_system_output(
        q, "conventional_rag", "Ru/C gave 44.2.", conv_chunks, top_k=5, use_llm_judge=False
    )
    ctx_res = score_system_output(
        q,
        "contextual_rag",
        "Over Ru/C with birch sawdust, monomer yield was 44.2 wt% on Klason lignin [p1 | 10.1039/D4GC99999X | p.2 | Table 1].",
        ctx_chunks,
        top_k=5,
        use_llm_judge=False,
    )
    comps = [QuestionComparison(question=q, conventional=conv_res, contextual=ctx_res, comparison_note="Contextual improved.")]
    report = BenchmarkReport(
        corpus_note="Unit test fixture.",
        corpus_paper_count=1,
        question_count=1,
        top_k=5,
        embedding_model="test-encoder",
        reranker_backend="lexical_fallback",
        aggregate_rows=build_aggregate_rows(comps),
        comparisons=comps,
    )
    assert ctx_res.metrics.citation_accuracy > conv_res.metrics.citation_accuracy
    assert ctx_res.metrics.complete_experimental_context > conv_res.metrics.complete_experimental_context

    json_p, csv_p, md_p = save_evaluation_artifacts(report, tmp_path / "eval")
    assert json_p.exists() and csv_p.exists() and md_p.exists()
    df = report_to_summary_dataframe(report)
    assert list(df["question_id"]) == ["Q_TEST", "OVERALL_MEAN"]
    md_text = render_evaluation_markdown(report)
    assert "Executive Comparison" in md_text
    assert "Q_TEST" in md_text
