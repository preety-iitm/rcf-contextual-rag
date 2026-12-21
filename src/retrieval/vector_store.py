"""Local disk Qdrant vector store wrapper (no Docker required).

Supports:
- Dense-only collections (Module 3 Conventional RAG baseline).
- Hybrid dense + sparse BM25 collections (Module 4 Contextual RAG).
- Metadata filtering by ``paper_id``, ``canonical_section``, ``chunk_type``,
  ``publication_year`` range, ``table_labels``, and arbitrary payload keys.
- Deterministic UUID5 point IDs from ``chunk_id`` for idempotent re-indexing.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient, models

from src.retrieval.embeddings import SparseVectorData
from src.schemas.chunk import TrackedChunk
from src.schemas.document import NOT_REPORTED

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"


class SearchFilter(BaseModel):
    """Typed metadata filter translated into Qdrant ``models.Filter``."""

    model_config = ConfigDict(extra="forbid")

    paper_ids: list[str] = Field(default_factory=list)
    canonical_sections: list[str] = Field(default_factory=list)
    chunk_types: list[str] = Field(default_factory=list)
    table_labels: list[str] = Field(default_factory=list)
    feedstocks: list[str] = Field(default_factory=list)
    catalysts: list[str] = Field(default_factory=list)
    solvents: list[str] = Field(default_factory=list)
    reactor_types: list[str] = Field(default_factory=list)
    # Exact-case 6-category payload fields (upgraded rcf_contextual schema)
    feedstock_names: list[str] = Field(default_factory=list)
    active_metals: list[str] = Field(default_factory=list)
    catalyst_names: list[str] = Field(default_factory=list)
    pretreatment_applied: bool | None = None
    reactor_type_names: list[str] = Field(default_factory=list)
    has_experimental_table: bool | None = None
    year_min: int | None = None
    year_max: int | None = None
    extra_match: dict[str, str | int | bool] = Field(default_factory=dict)

    def to_qdrant_filter(self) -> models.Filter | None:
        must: list[models.Condition] = []
        if self.paper_ids:
            must.append(
                models.FieldCondition(key="paper_id", match=models.MatchAny(any=self.paper_ids))
            )
        if self.canonical_sections:
            must.append(
                models.FieldCondition(
                    key="canonical_section",
                    match=models.MatchAny(any=self.canonical_sections),
                )
            )
        if self.chunk_types:
            must.append(
                models.FieldCondition(
                    key="chunk_type",
                    match=models.MatchAny(any=self.chunk_types),
                )
            )
        if self.table_labels:
            must.append(
                models.FieldCondition(
                    key="table_labels",
                    match=models.MatchAny(any=self.table_labels),
                )
            )
        if self.feedstocks:
            must.append(
                models.FieldCondition(
                    key="feedstocks",
                    match=models.MatchAny(any=[f.lower() for f in self.feedstocks]),
                )
            )
        if self.catalysts:
            must.append(
                models.FieldCondition(
                    key="catalysts",
                    match=models.MatchAny(any=[c.lower() for c in self.catalysts]),
                )
            )
        if self.solvents:
            must.append(
                models.FieldCondition(
                    key="solvents",
                    match=models.MatchAny(any=[s.lower() for s in self.solvents]),
                )
            )
        if self.reactor_types:
            must.append(
                models.FieldCondition(
                    key="reactor_types",
                    match=models.MatchAny(any=[r.lower() for r in self.reactor_types]),
                )
            )
        if self.feedstock_names:
            must.append(
                models.FieldCondition(
                    key="feedstock_name",
                    match=models.MatchAny(any=self.feedstock_names),
                )
            )
        if self.active_metals:
            must.append(
                models.FieldCondition(
                    key="active_metal",
                    match=models.MatchAny(any=self.active_metals),
                )
            )
        if self.catalyst_names:
            must.append(
                models.FieldCondition(
                    key="catalyst_name",
                    match=models.MatchAny(any=self.catalyst_names),
                )
            )
        if self.pretreatment_applied is not None:
            must.append(
                models.FieldCondition(
                    key="pretreatment_applied",
                    match=models.MatchValue(value=self.pretreatment_applied),
                )
            )
        if self.reactor_type_names:
            must.append(
                models.FieldCondition(
                    key="reactor_type",
                    match=models.MatchAny(any=self.reactor_type_names),
                )
            )
        if self.has_experimental_table is not None:
            must.append(
                models.FieldCondition(
                    key="has_experimental_table",
                    match=models.MatchValue(value=self.has_experimental_table),
                )
            )
        if self.year_min is not None or self.year_max is not None:
            must.append(
                models.FieldCondition(
                    key="publication_year",
                    range=models.Range(gte=self.year_min, lte=self.year_max),
                )
            )
        for key, value in self.extra_match.items():
            must.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=value))
            )
        return models.Filter(must=must) if must else None


class RetrievedChunk(BaseModel):
    """Typed retrieval hit preserving full scientific provenance."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    score: float
    retrieval_mode: str = "dense"

    paper_id: str
    doi: str = NOT_REPORTED
    title: str = NOT_REPORTED
    publication_year: int | None = None
    canonical_section: str
    section_path: list[str] = Field(default_factory=list)
    chunk_type: str

    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    page_numbers: list[int] = Field(default_factory=list)
    element_ids: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    table_labels: list[str] = Field(default_factory=list)
    figure_ids: list[str] = Field(default_factory=list)
    figure_labels: list[str] = Field(default_factory=list)
    row_indices: list[int] = Field(default_factory=list)

    text: str
    verbatim_text: str
    context_header: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUID5 string from ``chunk_id`` for idempotent upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rcf-contextual-rag:{chunk_id}"))


def chunk_to_payload(
    chunk: TrackedChunk,
    *,
    indexed_text: str | None = None,
    context_header: str = "",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a ``TrackedChunk`` plus optional enrichment metadata for Qdrant payload."""
    payload: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.chunk_index,
        "chunk_type": chunk.chunk_type,
        "paper_id": chunk.paper_id,
        "doi": chunk.doi,
        "title": chunk.title,
        "publication_year": chunk.publication_year,
        "canonical_section": chunk.canonical_section,
        "section_path": list(chunk.section_path),
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "page_numbers": list(chunk.page_numbers),
        "element_ids": list(chunk.element_ids),
        "table_ids": list(chunk.table_ids),
        "table_labels": list(chunk.table_labels),
        "figure_ids": list(chunk.figure_ids),
        "figure_labels": list(chunk.figure_labels),
        "row_indices": list(chunk.row_indices),
        "text": indexed_text if indexed_text is not None else chunk.text,
        "raw_chunk_text": chunk.text,
        "verbatim_text": chunk.verbatim_text,
        "context_header": context_header,
        "token_estimate": chunk.token_estimate,
    }
    if extra_metadata:
        payload.update(extra_metadata)
    return payload


def _point_to_retrieved(point: Any, retrieval_mode: str) -> RetrievedChunk:
    payload = dict(getattr(point, "payload", None) or {})
    known_keys = {
        "chunk_id", "paper_id", "doi", "title", "publication_year",
        "canonical_section", "section_path", "chunk_type", "page_start",
        "page_end", "page_numbers", "element_ids", "table_ids", "table_labels",
        "figure_ids", "figure_labels", "row_indices", "text", "verbatim_text",
        "context_header",
    }
    extra = {k: v for k, v in payload.items() if k not in known_keys}
    return RetrievedChunk(
        chunk_id=str(payload["chunk_id"]),
        score=float(getattr(point, "score", 0.0) or 0.0),
        retrieval_mode=retrieval_mode,
        paper_id=str(payload["paper_id"]),
        doi=str(payload.get("doi", NOT_REPORTED)),
        title=str(payload.get("title", NOT_REPORTED)),
        publication_year=payload.get("publication_year"),
        canonical_section=str(payload.get("canonical_section", "Other")),
        section_path=list(payload.get("section_path") or []),
        chunk_type=str(payload.get("chunk_type", "prose")),
        page_start=int(payload.get("page_start", 1)),
        page_end=int(payload.get("page_end", 1)),
        page_numbers=[int(p) for p in (payload.get("page_numbers") or [1])],
        element_ids=list(payload.get("element_ids") or []),
        table_ids=list(payload.get("table_ids") or []),
        table_labels=list(payload.get("table_labels") or []),
        figure_ids=list(payload.get("figure_ids") or []),
        figure_labels=list(payload.get("figure_labels") or []),
        row_indices=[int(r) for r in (payload.get("row_indices") or [])],
        text=str(payload.get("text", "")),
        verbatim_text=str(payload.get("verbatim_text", "")),
        context_header=str(payload.get("context_header", "")),
        metadata=extra,
    )


class LocalQdrantStore:
    """Thin wrapper over ``QdrantClient(path=...)`` supporting dense and hybrid search."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.path))

    def collection_exists(self, collection_name: str) -> bool:
        return bool(self.client.collection_exists(collection_name=collection_name))

    def count(self, collection_name: str) -> int:
        if not self.collection_exists(collection_name):
            return 0
        res = self.client.count(collection_name=collection_name, exact=True)
        return int(res.count)

    def ensure_collection(
        self,
        collection_name: str,
        dense_dim: int,
        *,
        enable_sparse: bool = False,
        recreate: bool = False,
    ) -> None:
        exists = self.collection_exists(collection_name)
        if exists and recreate:
            self.client.delete_collection(collection_name=collection_name)
            exists = False
        if exists:
            return

        vectors_config = {
            DENSE_VECTOR_NAME: models.VectorParams(
                size=dense_dim,
                distance=models.Distance.COSINE,
            )
        }
        sparse_config = (
            {SPARSE_VECTOR_NAME: models.SparseVectorParams()}
            if enable_sparse
            else None
        )
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_config,
        )
        logger.info(
            "Created local Qdrant collection %r (dim=%d, sparse=%s) at %s",
            collection_name,
            dense_dim,
            enable_sparse,
            self.path,
        )

    def upsert_points(
        self,
        collection_name: str,
        chunk_ids: Sequence[str],
        dense_vectors: Sequence[Sequence[float]],
        payloads: Sequence[dict[str, Any]],
        sparse_vectors: Sequence[SparseVectorData] | None = None,
        batch_size: int = 64,
    ) -> int:
        if not (len(chunk_ids) == len(dense_vectors) == len(payloads)):
            raise ValueError("chunk_ids, dense_vectors, and payloads must have equal length.")
        if sparse_vectors is not None and len(sparse_vectors) != len(chunk_ids):
            raise ValueError("sparse_vectors length must match chunk_ids length.")

        points: list[models.PointStruct] = []
        for idx, cid in enumerate(chunk_ids):
            vec_dict: dict[str, Any] = {DENSE_VECTOR_NAME: list(dense_vectors[idx])}
            if sparse_vectors is not None:
                sv = sparse_vectors[idx]
                vec_dict[SPARSE_VECTOR_NAME] = models.SparseVector(
                    indices=list(sv.indices),
                    values=list(sv.values),
                )
            points.append(
                models.PointStruct(
                    id=chunk_id_to_point_id(cid),
                    vector=vec_dict,
                    payload=payloads[idx],
                )
            )

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self.client.upsert(collection_name=collection_name, points=batch, wait=True)
        return len(points)

    def search_dense(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
    ) -> list[RetrievedChunk]:
        q_filter = search_filter.to_qdrant_filter() if search_filter else None
        resp = self.client.query_points(
            collection_name=collection_name,
            query=list(query_vector),
            using=DENSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return [_point_to_retrieved(p, "dense") for p in resp.points]

    def search_sparse(
        self,
        collection_name: str,
        sparse_vector: SparseVectorData,
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not sparse_vector.indices:
            return []
        q_filter = search_filter.to_qdrant_filter() if search_filter else None
        resp = self.client.query_points(
            collection_name=collection_name,
            query=models.SparseVector(
                indices=list(sparse_vector.indices),
                values=list(sparse_vector.values),
            ),
            using=SPARSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return [_point_to_retrieved(p, "bm25") for p in resp.points]

    def search_hybrid_rrf(
        self,
        collection_name: str,
        dense_vector: Sequence[float],
        sparse_vector: SparseVectorData,
        *,
        top_k: int = 8,
        prefetch_k: int = 20,
        search_filter: SearchFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Hybrid dense + BM25 sparse search fused with Reciprocal Rank Fusion (RRF)."""
        if not sparse_vector.indices:
            return self.search_dense(
                collection_name=collection_name,
                query_vector=dense_vector,
                top_k=top_k,
                search_filter=search_filter,
            )
        q_filter = search_filter.to_qdrant_filter() if search_filter else None
        resp = self.client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=list(dense_vector),
                    using=DENSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_k,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=list(sparse_vector.indices),
                        values=list(sparse_vector.values),
                    ),
                    using=SPARSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return [_point_to_retrieved(p, "hybrid_rrf") for p in resp.points]

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "LocalQdrantStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
