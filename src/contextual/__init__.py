"""Upgraded Module 4: Contextual Metadata Enrichment & Experiment-Level Qdrant Indexing."""

from src.contextual.contextualizer import (
    CONTEXTUAL_COLLECTION,
    PAYLOAD_INDEX_FIELDS,
    EnrichedChunk,
    contextualize_with_experiments,
    index_enriched_chunks_qdrant,
)

__all__ = [
    "CONTEXTUAL_COLLECTION",
    "EnrichedChunk",
    "PAYLOAD_INDEX_FIELDS",
    "contextualize_with_experiments",
    "index_enriched_chunks_qdrant",
]
