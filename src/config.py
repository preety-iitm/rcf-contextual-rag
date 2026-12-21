"""Centralized configuration for rcf-contextual-rag.

Uses Pydantic Settings (v2) to load configuration from environment variables and
the project-level ``.env`` file while preserving locked architectural defaults.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings across all pipeline modules."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Paths (relative paths resolve against PROJECT_ROOT)
    # ------------------------------------------------------------------
    raw_papers_dir: Path = Field(default=Path("data/raw_papers"))
    parsed_docs_dir: Path = Field(default=Path("data/parsed"))
    processed_chunks_dir: Path = Field(default=Path("data/chunks"))
    extracted_datasets_dir: Path = Field(default=Path("data/datasets"))
    extracted_dir: Path = Field(default=Path("data/extracted"))
    eval_dir: Path = Field(default=Path("data/eval"))
    qdrant_path: Path = Field(default=Path("data/qdrant_db"))
    llm_cache_path: Path = Field(default=Path("data/llm_cache.sqlite"))

    # ------------------------------------------------------------------
    # PDF Ingestion (IBM Docling primary + PyMuPDF metadata & fallback)
    # ------------------------------------------------------------------
    docling_do_ocr: bool = Field(
        default=False,
        description="Locked POC default: OCR disabled for born-digital scientific PDFs.",
    )
    docling_do_table_structure: bool = Field(
        default=True,
        description="Locked POC default: Docling TableFormer structure extraction enabled.",
    )
    docling_num_threads: int = Field(default=4, ge=1, le=64)
    docling_fallback_on_error: bool = Field(default=True)
    corpus_max_papers: int = Field(default=20, ge=1, le=1000)

    # ------------------------------------------------------------------
    # Embeddings & Reranking (local execution)
    # ------------------------------------------------------------------
    embedding_model: str = Field(default="Qwen/Qwen3-Embedding-0.6B")
    embedding_device: Literal["auto", "cpu", "cuda"] = Field(default="auto")
    reranker_backend: Literal["flashrank", "bge-reranker-v2-m3"] = Field(
        default="flashrank"
    )
    reranker_model: str = Field(default="ms-marco-MiniLM-L-12-v2")
    bge_reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3")

    # ------------------------------------------------------------------
    # Strictly Free-Tier LLM Layer (no Groq; OpenAI-compatible providers)
    # ------------------------------------------------------------------
    nvidia_api_key: SecretStr | None = Field(default=None)
    nvidia_base_url: str = Field(default="https://integrate.api.nvidia.com/v1")
    nvidia_primary_model: str = Field(default="moonshotai/kimi-k3.1-pro")
    nvidia_secondary_model: str = Field(
        default="z-ai/glm-5.3-flash",
        validation_alias=AliasChoices("NVIDIA_SECONDARY_MODEL", "NVIDEA_SECONDARY_MODEL"),
    )
    nvidia_fallback_model: str = Field(default="qwen/qwen4-35b-a3b")

    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_lite_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_fast_model: str = Field(default="gemini-3.8-flash")
    gemini_model: str = Field(default="gemini-helium")
    gemini_fallback_model: str = Field(default="gemini-4-hydrogen")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    mistral_api_key: SecretStr | None = Field(default=None)
    mistral_base_url: str = Field(default="https://api.mistral.ai/v1")
    mistral_small_model: str = Field(default="mistral-small-latest")
    mistral_large_model: str = Field(default="mistral-large-latest")

    groq_api_key: SecretStr | None = Field(default=None)
    groq_model: str = Field(default="llama-3.3-70b-versatile")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1")

    openrouter_api_key: SecretStr | None = Field(default=None)
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    openrouter_model: str = Field(default="nvidia/nemotron-3-ultra-550b-a55b:free")
    openrouter_qwen_model: str = Field(default="qwen/qwen3.8-27b:free")
    openrouter_qwen_coder_model: str = Field(default="qwen/qwen3-coder:free")
    openrouter_mistral_model: str = Field(default="mistralai/mistral-small-3.2-24b-instruct:free")
    openrouter_nemotron_model: str = Field(default="nvidia/nemotron-3-ultra-550b-a55b:free")

    llm_requests_per_minute: int = Field(default=12, ge=1, le=300)
    llm_max_retries: int = Field(default=4, ge=0, le=10)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def resolve_path(self, path: Path) -> Path:
        """Resolve a relative path against ``PROJECT_ROOT``."""
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def resolved_raw_papers_dir(self) -> Path:
        return self.resolve_path(self.raw_papers_dir)

    @property
    def resolved_parsed_docs_dir(self) -> Path:
        return self.resolve_path(self.parsed_docs_dir)

    @property
    def resolved_processed_chunks_dir(self) -> Path:
        return self.resolve_path(self.processed_chunks_dir)

    @property
    def resolved_extracted_datasets_dir(self) -> Path:
        return self.resolve_path(self.extracted_datasets_dir)

    @property
    def resolved_extracted_dir(self) -> Path:
        return self.resolve_path(self.extracted_dir)

    @property
    def resolved_eval_dir(self) -> Path:
        return self.resolve_path(self.eval_dir)

    @property
    def resolved_qdrant_path(self) -> Path:
        return self.resolve_path(self.qdrant_path)

    @property
    def resolved_llm_cache_path(self) -> Path:
        return self.resolve_path(self.llm_cache_path)

    def ensure_directories(self) -> None:
        """Create required local data directories if they do not exist."""
        for directory in (
            self.resolved_raw_papers_dir,
            self.resolved_parsed_docs_dir,
            self.resolved_processed_chunks_dir,
            self.resolved_extracted_datasets_dir,
            self.resolved_extracted_dir,
            self.resolved_eval_dir,
            self.resolved_qdrant_path,
            self.resolved_llm_cache_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton ``Settings`` instance."""
    return Settings()
