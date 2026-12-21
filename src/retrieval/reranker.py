"""Local cross-encoder rerankers for hybrid scientific retrieval (Module 5).

Backends:
- ``FlashRankReranker`` (default, CPU-friendly ONNX ``ms-marco-MiniLM-L-12-v2``)
- ``BgeCrossEncoderReranker`` (``BAAI/bge-reranker-v2-m3`` via ``sentence-transformers``)
- ``LexicalOverlapReranker`` (zero-download deterministic fallback, explicitly tagged)

Every reranker preserves all provenance fields and stores ``pre_rerank_rank``
and ``pre_rerank_score`` inside ``metadata`` for transparent auditing.
"""

from __future__ import annotations

import logging
from typing import Protocol, Sequence

from src.config import Settings, get_settings
from src.retrieval.embeddings import resolve_torch_device, tokenize_scientific_text
from src.retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

MAX_CPU_RERANK_CANDIDATES = 12


class RerankerProtocol(Protocol):
    """Protocol satisfied by all local rerankers and test stubs."""

    @property
    def backend_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...


def _clone_reranked(
    chunk: RetrievedChunk,
    *,
    new_score: float,
    pre_rank: int,
    backend_tag: str,
) -> RetrievedChunk:
    meta = dict(chunk.metadata)
    meta["pre_rerank_score"] = round(float(chunk.score), 6)
    meta["pre_rerank_rank"] = pre_rank
    meta["reranker_backend"] = backend_tag
    return chunk.model_copy(
        update={
            "score": float(new_score),
            "retrieval_mode": f"{chunk.retrieval_mode}+{backend_tag}",
            "metadata": meta,
        }
    )


class LexicalOverlapReranker:
    """Deterministic chemical-token overlap reranker (offline fallback)."""

    def __init__(self) -> None:
        self._backend_name = "lexical_fallback"
        self._model_name = "chemical-token-overlap-v1"

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        q_tokens = set(tokenize_scientific_text(query))
        scored: list[tuple[float, int, RetrievedChunk]] = []
        for idx, ch in enumerate(candidates):
            d_tokens = set(tokenize_scientific_text(ch.text))
            overlap = len(q_tokens & d_tokens) / float(len(q_tokens)) if q_tokens else 0.0
            # Small tie-break bonus favoring table chunks on numeric/yield queries
            table_bonus = 0.05 if ch.chunk_type in {"table", "table_row_group"} else 0.0
            combined = (0.7 * overlap) + (0.25 * min(ch.score, 1.0)) + table_bonus
            scored.append((round(combined, 6), idx, ch))
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        return [
            _clone_reranked(ch, new_score=score, pre_rank=idx + 1, backend_tag=self._backend_name)
            for score, idx, ch in scored[:top_k]
        ]


class FlashRankReranker:
    """CPU-friendly ONNX cross-encoder reranker via ``flashrank``."""

    def __init__(
        self,
        model_name: str | None = None,
        settings: Settings | None = None,
        allow_fallback: bool = True,
    ) -> None:
        cfg = settings or get_settings()
        self._model_name = model_name or cfg.reranker_model
        self._allow_fallback = allow_fallback
        self._ranker = None
        self._fallback: LexicalOverlapReranker | None = None

    @property
    def backend_name(self) -> str:
        return "flashrank" if self._fallback is None else self._fallback.backend_name

    @property
    def model_name(self) -> str:
        return self._model_name if self._fallback is None else self._fallback.model_name

    def _load(self) -> object | None:
        if self._ranker is not None:
            return self._ranker
        if self._fallback is not None:
            return None
        try:
            from flashrank import Ranker

            logger.info("Loading FlashRank reranker model %s ...", self._model_name)
            self._ranker = Ranker(model_name=self._model_name)
            return self._ranker
        except Exception as exc:
            if not self._allow_fallback:
                raise
            logger.warning(
                "FlashRank unavailable (%s: %s); falling back to LexicalOverlapReranker.",
                type(exc).__name__,
                exc,
            )
            self._fallback = LexicalOverlapReranker()
            return None

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        device = resolve_torch_device("auto")
        effective_candidates = (
            candidates[: max(top_k, MAX_CPU_RERANK_CANDIDATES)]
            if device == "cpu"
            else candidates
        )
        ranker = self._load()
        if ranker is None and self._fallback is not None:
            return self._fallback.rerank(query, effective_candidates, top_k=top_k)

        from flashrank import RerankRequest

        passages = [
            {"id": idx, "text": ch.text[:2500]}
            for idx, ch in enumerate(effective_candidates)
        ]
        try:
            results = ranker.rerank(RerankRequest(query=query, passages=passages))  # type: ignore[union-attr]
        except Exception as exc:
            if not self._allow_fallback:
                raise
            logger.warning("FlashRank inference failed (%s); falling back to lexical overlap.", exc)
            return LexicalOverlapReranker().rerank(query, effective_candidates, top_k=top_k)

        out: list[RetrievedChunk] = []
        for item in results[:top_k]:
            orig_idx = int(item["id"])
            score = float(item["score"])
            out.append(
                _clone_reranked(
                    effective_candidates[orig_idx],
                    new_score=score,
                    pre_rank=orig_idx + 1,
                    backend_tag="flashrank",
                )
            )
        return out


class BgeCrossEncoderReranker:
    """High-accuracy cross-encoder reranker (``BAAI/bge-reranker-v2-m3``)."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        settings: Settings | None = None,
        allow_fallback: bool = True,
    ) -> None:
        cfg = settings or get_settings()
        self._model_name = model_name or cfg.bge_reranker_model
        self._device = resolve_torch_device(device or cfg.embedding_device)
        self._allow_fallback = allow_fallback
        self._model = None
        self._fallback: LexicalOverlapReranker | None = None

    @property
    def backend_name(self) -> str:
        return "bge_reranker" if self._fallback is None else self._fallback.backend_name

    @property
    def model_name(self) -> str:
        return self._model_name if self._fallback is None else self._fallback.model_name

    def _load(self) -> object | None:
        if self._model is not None:
            return self._model
        if self._fallback is not None:
            return None
        try:
            from sentence_transformers import CrossEncoder

            logger.info(
                "Loading CrossEncoder reranker %s on device=%s ...",
                self._model_name,
                self._device,
            )
            self._model = CrossEncoder(self._model_name, device=self._device)
            return self._model
        except Exception as exc:
            if not self._allow_fallback:
                raise
            logger.warning(
                "BGE CrossEncoder unavailable (%s: %s); falling back to LexicalOverlapReranker.",
                type(exc).__name__,
                exc,
            )
            self._fallback = LexicalOverlapReranker()
            return None

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._load()
        if model is None and self._fallback is not None:
            return self._fallback.rerank(query, candidates, top_k=top_k)

        pairs = [(query, ch.text[:2500]) for ch in candidates]
        scores = model.predict(pairs)  # type: ignore[union-attr]
        ranked = sorted(
            [(float(s), idx, ch) for idx, (s, ch) in enumerate(zip(scores, candidates))],
            key=lambda item: (item[0], -item[1]),
            reverse=True,
        )
        return [
            _clone_reranked(ch, new_score=score, pre_rank=idx + 1, backend_tag="bge_reranker")
            for score, idx, ch in ranked[:top_k]
        ]


def build_reranker(
    settings: Settings | None = None,
    *,
    allow_fallback: bool = True,
) -> RerankerProtocol:
    """Instantiate the configured local reranker backend from ``Settings``.

    Auto-detects GPU vs. CPU: on CPU, defaults to lightweight ONNX FlashRank
    (avoiding heavy ``BAAI/bge-reranker-v2-m3`` latency during interactive Q&A).
    """
    cfg = settings or get_settings()
    device = resolve_torch_device(cfg.embedding_device)
    if cfg.reranker_backend == "bge-reranker-v2-m3":
        if device == "cpu":
            logger.info(
                "CPU detected; using lightweight FlashRank (%s) instead of %s for low-latency reranking.",
                cfg.reranker_model,
                cfg.bge_reranker_model,
            )
            return FlashRankReranker(settings=cfg, allow_fallback=allow_fallback)
        return BgeCrossEncoderReranker(settings=cfg, allow_fallback=allow_fallback)
    return FlashRankReranker(settings=cfg, allow_fallback=allow_fallback)
