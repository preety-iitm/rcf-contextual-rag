"""Local dense (``BAAI/bge-m3``) and sparse (chemistry-aware BM25) encoders.

- ``BgeM3DenseEncoder`` lazily loads ``sentence_transformers.SentenceTransformer``
  on the configured device (``auto`` selects CUDA if available, else CPU) and
  produces L2-normalized 1024-d vectors.
- ``BM25SparseEncoder`` computes persisted BM25 term-frequency/IDF sparse
  vectors (``indices``, ``values``) while preserving chemical tokens such as
  ``Ru/C``, ``Ni/Al2O3``, ``beta-O-4``, ``H2``, and ``wt%``. Persisting
  ``bm25_state.json`` prevents vocabulary drift between index time and query time.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Preserve chemical formulas, catalyst notations, ratios, hyphenated ligands, and numeric units.
_SCI_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)*%?"
    r"(?:\.[0-9]+)?",
)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
        "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "above", "below", "to",
        "from", "up", "down", "in", "out", "on", "off", "over", "under",
        "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "of", "as", "that", "this", "these",
        "those", "it", "its", "their", "our", "we", "they", "which", "who",
        "such", "can", "may", "might", "will", "would", "could", "should",
    }
)


class DenseEncoderProtocol(Protocol):
    """Protocol implemented by ``BgeM3DenseEncoder`` and lightweight test stubs."""

    @property
    def model_name(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    def encode_documents(self, texts: Sequence[str], batch_size: int = 8) -> list[list[float]]: ...

    def encode_query(self, query: str) -> list[float]: ...


class SparseVectorData(BaseModel):
    """Serializable sparse vector payload compatible with Qdrant ``SparseVector``."""

    model_config = ConfigDict(extra="forbid")

    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)


def resolve_torch_device(requested: str = "auto") -> str:
    """Resolve ``auto`` device to ``cuda`` when available, otherwise ``cpu``."""
    req = requested.lower().strip()
    if req in {"cpu", "cuda"}:
        return req
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class BgeM3DenseEncoder:
    """Lazy-loading local ``BAAI/bge-m3`` dense embedder via ``sentence-transformers``."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._model_name = model_name or cfg.embedding_model
        self._device = resolve_torch_device(device or cfg.embedding_device)
        self._model = None
        self._dim: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return self._device

    def _load(self) -> object:
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        logger.info("Loading dense embedding model %s on device=%s ...", self._model_name, self._device)
        st_kwargs: dict[str, object] = {"device": self._device}
        if self._device == "cpu":
            # Avoid 10-20x slowdown from emulated bfloat16 on CPUs without native BF16
            import torch

            st_kwargs["model_kwargs"] = {"dtype": torch.float32}
        self._model = SentenceTransformer(self._model_name, **st_kwargs)  # type: ignore[arg-type]
        # Cap excessive default max_seq_length (e.g., 32768 in Qwen3-Embedding) for fast CPU encoding
        if self._device == "cpu" and getattr(self._model, "max_seq_length", 512) > 768:
            self._model.max_seq_length = 640
        dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        if callable(dim_fn):
            raw_dim = dim_fn()
            if isinstance(raw_dim, int) and raw_dim > 0:
                self._dim = raw_dim
        return self._model

    @property
    def embedding_dim(self) -> int:
        if self._dim is None:
            self._load()
        if self._dim is None:
            vec = self.encode_query("dimension probe")
            self._dim = len(vec)
        return self._dim

    def encode_documents(self, texts: Sequence[str], batch_size: int = 8) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        embeddings = model.encode(  # type: ignore[attr-defined]
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        rows = [[float(x) for x in vec] for vec in embeddings]
        if rows and self._dim is None:
            self._dim = len(rows[0])
        return rows

    def encode_query(self, query: str) -> list[float]:
        model = self._load()
        prompts = getattr(model, "prompts", None) or {}
        if isinstance(prompts, dict) and "query" in prompts:
            embeddings = model.encode(  # type: ignore[attr-defined]
                [query],
                batch_size=1,
                prompt_name="query",
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            row = [float(x) for x in embeddings[0]]
            if self._dim is None:
                self._dim = len(row)
            return row
        return self.encode_documents([query], batch_size=1)[0]


def tokenize_scientific_text(text: str) -> list[str]:
    """Tokenize text while retaining catalysts, formulas, numbers, and units."""
    if not text:
        return []
    tokens: list[str] = []
    for match in _SCI_TOKEN_RE.finditer(text.lower()):
        tok = match.group(0).strip("-/")
        if not tok:
            continue
        if tok in _STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            # Keep single-letter elements/supports only when part of Ru/C etc. (already kept by regex)
            continue
        tokens.append(tok)
    return tokens


class BM25SparseEncoder:
    """Persisted chemistry-aware BM25 encoder emitting Qdrant sparse vectors."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0
        self.num_docs: int = 0

    @property
    def is_fitted(self) -> bool:
        return self.num_docs > 0 and bool(self.vocab)

    def fit(self, corpus: Sequence[str]) -> "BM25SparseEncoder":
        """Fit BM25 vocabulary and Robertson-Sparck Jones IDF over ``corpus``."""
        doc_tokens = [tokenize_scientific_text(doc) for doc in corpus]
        n_docs = len(doc_tokens)
        if n_docs == 0:
            self.vocab = {}
            self.idf = {}
            self.avgdl = 0.0
            self.num_docs = 0
            return self

        df: Counter[str] = Counter()
        total_len = 0
        for toks in doc_tokens:
            total_len += len(toks)
            for term in set(toks):
                df[term] += 1

        self.num_docs = n_docs
        self.avgdl = total_len / float(n_docs) if n_docs else 1.0
        sorted_terms = sorted(df.keys())
        self.vocab = {term: idx for idx, term in enumerate(sorted_terms)}
        self.idf = {}
        for term, freq in df.items():
            # Positive-shifted BM25 IDF (avoids negative weights on small 10-20 paper corpora)
            self.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        return self

    def encode_document(self, text: str) -> SparseVectorData:
        if not self.is_fitted:
            raise RuntimeError("BM25SparseEncoder must be fitted or loaded before encoding.")
        toks = tokenize_scientific_text(text)
        if not toks:
            return SparseVectorData()
        dl = float(len(toks))
        avgdl = self.avgdl or 1.0
        counts = Counter(toks)
        indices: list[int] = []
        values: list[float] = []
        for term, tf in counts.items():
            if term not in self.vocab:
                continue
            idf = self.idf[term]
            denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
            weight = idf * ((tf * (self.k1 + 1.0)) / denom)
            if weight > 0.0:
                indices.append(self.vocab[term])
                values.append(round(weight, 6))
        pairs = sorted(zip(indices, values), key=lambda p: p[0])
        return SparseVectorData(
            indices=[p[0] for p in pairs],
            values=[p[1] for p in pairs],
        )

    def encode_documents(self, texts: Sequence[str]) -> list[SparseVectorData]:
        return [self.encode_document(t) for t in texts]

    def encode_query(self, query: str) -> SparseVectorData:
        if not self.is_fitted:
            raise RuntimeError("BM25SparseEncoder must be fitted or loaded before encoding.")
        toks = tokenize_scientific_text(query)
        if not toks:
            return SparseVectorData()
        counts = Counter(toks)
        indices: list[int] = []
        values: list[float] = []
        for term, qtf in counts.items():
            if term not in self.vocab:
                continue
            weight = self.idf[term] * (1.0 + math.log(qtf))
            if weight > 0.0:
                indices.append(self.vocab[term])
                values.append(round(weight, 6))
        pairs = sorted(zip(indices, values), key=lambda p: p[0])
        return SparseVectorData(
            indices=[p[0] for p in pairs],
            values=[p[1] for p in pairs],
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "num_docs": self.num_docs,
            "avgdl": self.avgdl,
            "vocab": self.vocab,
            "idf": self.idf,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "BM25SparseEncoder":
        data = json.loads(path.read_text(encoding="utf-8"))
        enc = cls(k1=float(data["k1"]), b=float(data["b"]))
        enc.num_docs = int(data["num_docs"])
        enc.avgdl = float(data["avgdl"])
        enc.vocab = {str(k): int(v) for k, v in data["vocab"].items()}
        enc.idf = {str(k): float(v) for k, v in data["idf"].items()}
        return enc
