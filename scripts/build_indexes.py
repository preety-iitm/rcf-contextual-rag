"""CLI entry point for building local Qdrant vector indexes.

Supports:
    --mode conventional : Dense-only BAAI/bge-m3 baseline (Module 3)
    --mode contextual   : Contextual enrichment + hybrid dense/BM25 + metadata (Module 4)
    --mode all          : Builds both collections apples-to-apples

Examples:
    python scripts/build_indexes.py --mode conventional --recreate
    python scripts/build_indexes.py --mode contextual --recreate
    python scripts/build_indexes.py --mode all --recreate --use-llm-context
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
from src.llm.client import FreeTierLLMClient
from src.rag.contextual import (
    CONTEXTUAL_COLLECTION,
    DEFAULT_BM25_STATE_FILENAME,
    DEFAULT_CONTEXTUAL_JSONL_FILENAME,
    ContextualHybridIndexer,
    contextualize_document,
    save_contextual_chunks_jsonl,
)
from src.rag.conventional import (
    CONVENTIONAL_COLLECTION,
    ConventionalRAGPipeline,
    load_chunks_jsonl,
)
from src.retrieval.embeddings import BgeM3DenseEncoder
from src.retrieval.vector_store import LocalQdrantStore
from src.schemas.chunk import PreprocessedDocument

logger = logging.getLogger("build_indexes")


def _discover_preprocessed_jsons(chunks_dir: Path) -> list[Path]:
    if not chunks_dir.exists():
        return []
    return sorted(
        p.resolve()
        for p in chunks_dir.iterdir()
        if p.is_file() and p.name.endswith("_preprocessed.json")
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Build local disk Qdrant indexes for Conventional and Contextual RAG."
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=settings.resolved_processed_chunks_dir / "conventional_chunks.jsonl",
        help="Path to Module 2 conventional_chunks.jsonl (for conventional mode).",
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=settings.resolved_processed_chunks_dir,
        help="Directory holding *_preprocessed.json (for contextual mode; outputs JSONL + BM25 state).",
    )
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=settings.resolved_qdrant_path,
        help="Local disk directory for Qdrant storage (default: data/qdrant_db).",
    )
    parser.add_argument(
        "--conventional-collection",
        type=str,
        default=CONVENTIONAL_COLLECTION,
    )
    parser.add_argument(
        "--contextual-collection",
        type=str,
        default=CONTEXTUAL_COLLECTION,
    )
    parser.add_argument(
        "--mode",
        choices=("conventional", "contextual", "all"),
        default="all",
        help="Which index(es) to build.",
    )
    parser.add_argument(
        "--use-llm-context",
        action="store_true",
        help="Augment deterministic context headers with cached free-tier LLM situating notes.",
    )
    parser.add_argument(
        "--paper-id",
        action="append",
        default=None,
        help="Optional paper_id filter (repeatable) for apples-to-apples subset indexing.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--recreate", action="store_true", help="Drop and rebuild target collection(s).")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    settings = get_settings()
    settings.qdrant_path = args.qdrant_path if args.qdrant_path.is_absolute() else args.qdrant_path.resolve()
    chunks_dir = args.chunks_dir if args.chunks_dir.is_absolute() else args.chunks_dir.resolve()
    chunks_path = args.chunks if args.chunks.is_absolute() else args.chunks.resolve()

    run_conv = args.mode in {"conventional", "all"}
    run_ctx = args.mode in {"contextual", "all"}

    if run_conv and not chunks_path.exists():
        logger.error("Chunk file not found: %s. Run Module 2 first.", chunks_path)
        return 1

    preprocessed_files = _discover_preprocessed_jsons(chunks_dir) if run_ctx else []
    if run_ctx and not preprocessed_files:
        logger.error("No *_preprocessed.json files found in %s. Run Module 2 first.", chunks_dir)
        return 1

    encoder = BgeM3DenseEncoder(settings=settings)
    with LocalQdrantStore(settings.qdrant_path) as store:
        if run_conv:
            conv_chunks = load_chunks_jsonl(chunks_path)
            if args.paper_id:
                keep = set(args.paper_id)
                conv_chunks = [c for c in conv_chunks if c.paper_id in keep]
                if not conv_chunks:
                    logger.error("No conventional chunks matched --paper-id=%s", sorted(keep))
                    return 1
            conv_pipe = ConventionalRAGPipeline(
                settings=settings,
                store=store,
                encoder=encoder,
                collection_name=args.conventional_collection,
            )
            indexed_conv = conv_pipe.index_chunks(
                conv_chunks,
                recreate=args.recreate,
                batch_size=args.batch_size,
            )
            total_conv = store.count(args.conventional_collection)
            print("\n=== Conventional Index Build Summary ===")
            print(f"Collection: {args.conventional_collection} | Indexed: {indexed_conv} | Total: {total_conv}")

        if run_ctx:
            all_ctx_chunks = []
            llm_client: FreeTierLLMClient | None = None
            try:
                if args.use_llm_context:
                    llm_client = FreeTierLLMClient(settings=settings)
                for p_file in preprocessed_files:
                    p_doc = PreprocessedDocument.model_validate_json(p_file.read_text(encoding="utf-8"))
                    if args.paper_id and p_doc.metadata.paper_id not in set(args.paper_id):
                        continue
                    all_ctx_chunks.extend(
                        contextualize_document(
                            p_doc,
                            llm_client=llm_client,
                            use_llm=args.use_llm_context,
                        )
                    )
            finally:
                if llm_client is not None:
                    llm_client.close()

            ctx_jsonl = chunks_dir / DEFAULT_CONTEXTUAL_JSONL_FILENAME
            bm25_state = chunks_dir / DEFAULT_BM25_STATE_FILENAME
            saved_n = save_contextual_chunks_jsonl(all_ctx_chunks, ctx_jsonl)

            ctx_indexer = ContextualHybridIndexer(
                settings=settings,
                store=store,
                encoder=encoder,
                collection_name=args.contextual_collection,
                bm25_state_path=bm25_state,
            )
            indexed_ctx = ctx_indexer.index_chunks(
                all_ctx_chunks,
                recreate=args.recreate,
                batch_size=args.batch_size,
            )
            total_ctx = store.count(args.contextual_collection)
            print("\n=== Contextual Hybrid Index Build Summary ===")
            print(f"Collection: {args.contextual_collection} | Indexed: {indexed_ctx} | Total: {total_ctx}")
            print(f"Contextual JSONL: {ctx_jsonl} ({saved_n} chunks)")
            print(f"BM25 State:       {bm25_state}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
