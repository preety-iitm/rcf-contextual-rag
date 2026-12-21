"""Free-tier rate-limited OpenAI-compatible LLM client and SQLite cache (Module 3)."""

from src.llm.client import (
    EXTRACTION_GEMINI_FALLBACK,
    EXTRACTION_GEMINI_PRIMARY,
    EXTRACTION_OPENROUTER_FALLBACK,
    AllProvidersFailedError,
    FreeTierLLMClient,
    LLMClientError,
    LLMResponse,
    NoConfiguredProviderError,
    ProviderConfig,
    SQLiteLLMCache,
    build_default_providers,
    build_extraction_providers,
    extract_json_object,
    is_configured_api_key,
    is_gemini_helium_model,
)

__all__ = [
    "AllProvidersFailedError",
    "EXTRACTION_GEMINI_FALLBACK",
    "EXTRACTION_GEMINI_PRIMARY",
    "EXTRACTION_OPENROUTER_FALLBACK",
    "FreeTierLLMClient",
    "LLMClientError",
    "LLMResponse",
    "NoConfiguredProviderError",
    "ProviderConfig",
    "SQLiteLLMCache",
    "build_default_providers",
    "build_extraction_providers",
    "extract_json_object",
    "is_configured_api_key",
    "is_gemini_helium_model",
]
