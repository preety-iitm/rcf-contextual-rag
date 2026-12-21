"""Strictly free-tier, OpenAI-compatible LLM client with rate-limit throttling,
exponential backoff, local SQLite response caching, and automatic fallback:

    Primary:    Google Gemini Free Tier  (GEMINI_API_KEY, gemini-2.5-flash)
    Fallback 1: Groq Free Tier           (GROQ_API_KEY, llama-3.3-70b-versatile)
    Fallback 2: OpenRouter :free models  (OPENROUTER_API_KEY, *:free)

Treats both empty strings and placeholder keys (e.g., ``your_gemini_free_api_key``)
as unconfigured so no wasted or invalid authentication requests are sent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_PLACEHOLDER_PREFIXES = ("your_", "replace_", "enter_", "todo", "xxx", "<your")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class LLMClientError(RuntimeError):
    """Base error for LLM client failures."""


class NoConfiguredProviderError(LLMClientError):
    """Raised when no free-tier provider has a valid API key configured."""


class AllProvidersFailedError(LLMClientError):
    """Raised when every configured provider fails or exhausts retries."""

    def __init__(self, message: str, provider_errors: dict[str, str]) -> None:
        super().__init__(message)
        self.provider_errors = provider_errors


class ProviderConfig(BaseModel):
    """Immutable configuration for one OpenAI-compatible free-tier provider."""

    model_config = ConfigDict(extra="forbid")

    name: str
    api_key: SecretStr
    model: str
    base_url: str
    extra_headers: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=600.0)
    max_retries: int | None = Field(default=None, ge=0, le=10)
    fail_fast_on_402: bool = True
    fail_fast_on_429: bool = False
    fail_fast_on_404: bool = True


class LLMResponse(BaseModel):
    """Structured response metadata returned by ``FreeTierLLMClient``."""

    model_config = ConfigDict(extra="forbid")

    content: str
    provider: str
    model: str
    cached: bool = False
    cache_key: str
    attempts: int = Field(ge=0)
    fallback_used: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = Field(default=0.0, ge=0.0)
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class _CompletionsClientProtocol(Protocol):
    """Minimal protocol matching ``openai.OpenAI().chat.completions.create``."""

    def create(self, **kwargs: Any) -> Any: ...


def is_configured_api_key(value: SecretStr | str | None) -> bool:
    """Return ``True`` only when ``value`` looks like a real (non-placeholder) key."""
    if value is None:
        return False
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    cleaned = raw.strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    if any(lower.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return False
    if lower in {"none", "null", "changeme", "placeholder", "api_key"}:
        return False
    return True


EXTRACTION_GEMINI_PRIMARY = "gemini-helium"
EXTRACTION_GEMINI_FALLBACK = "gemini-4-hydrogen"
FAST_GEMINI_PRIMARY = "gemini-3.8-flash"
EXTRACTION_OPENROUTER_FALLBACK = "nvidia/nemotron-3-ultra-550b-a55b:free"
INTERACTIVE_MAX_RETRIES = 1  # 2 total attempts per provider (down from 5)
INTERACTIVE_TIMEOUT_SECONDS = 25.0


def is_gemini_helium_model(model_name: str) -> bool:
    """Return True for Gemini Helium models where sampling params must be omitted."""
    return "gemini-helium" in (model_name or "").strip().lower()


def build_default_providers(settings: Settings) -> list[ProviderConfig]:
    """Build project-wide default strictly free-tier chain (NVIDIA NIM first, no Groq):

    ``nvidia_primary`` -> ``nvidia_secondary`` -> ``nvidia_fallback``
    -> ``openrouter_nemotron`` -> ``gemini_lite`` -> ``gemini_fast``
    -> ``gemini_helium`` -> ``gemini_hydrogen``.
    """
    return build_interactive_providers(settings, tier="deep")


def build_extraction_providers(settings: Settings) -> list[ProviderConfig]:
    """Build Module 6 fallback chain:
    ``gemini-helium`` -> ``gemini-4-hydrogen`` -> ``nvidia/nemotron-3-ultra-550b-a55b:free``.

    Reuses configured ``GEMINI_API_KEY`` and ``OPENROUTER_API_KEY`` (ignoring blank
    or ``your_*`` placeholders) without mutating ``.env``.
    """
    providers: list[ProviderConfig] = []
    if is_configured_api_key(settings.gemini_api_key):
        providers.append(
            ProviderConfig(
                name="gemini",
                api_key=settings.gemini_api_key,  # type: ignore[arg-type]
                model=EXTRACTION_GEMINI_PRIMARY,
                base_url=settings.gemini_base_url,
            )
        )
        providers.append(
            ProviderConfig(
                name="gemini_hydrogen",
                api_key=settings.gemini_api_key,  # type: ignore[arg-type]
                model=EXTRACTION_GEMINI_FALLBACK,
                base_url=settings.gemini_base_url,
            )
        )
    if is_configured_api_key(settings.openrouter_api_key):
        providers.append(
            ProviderConfig(
                name="openrouter_nemotron",
                api_key=settings.openrouter_api_key,  # type: ignore[arg-type]
                model=EXTRACTION_OPENROUTER_FALLBACK,
                base_url=settings.openrouter_base_url,
                extra_headers={"X-Title": "rcf-contextual-rag"},
            )
        )
    return providers


_STARTUP_PROVIDERS_LOGGED = False
OPENROUTER_DEFAULT_HEADERS = {
    "HTTP-Referer": "https://github.com/rcf-contextual-rag",
    "X-Title": "RCF-Contextual-RAG",
}


def check_provider_readiness(settings: Settings) -> dict[str, bool]:
    """Return non-secret boolean readiness flags for free-tier providers (no Groq)."""
    return {
        "nvidia": is_configured_api_key(settings.nvidia_api_key),
        "gemini": is_configured_api_key(settings.gemini_api_key),
        "mistral": is_configured_api_key(settings.mistral_api_key),
        "openrouter": is_configured_api_key(settings.openrouter_api_key),
    }


def _log_startup_providers(settings: Settings) -> None:
    global _STARTUP_PROVIDERS_LOGGED
    if _STARTUP_PROVIDERS_LOGGED:
        return
    _STARTUP_PROVIDERS_LOGGED = True
    readiness = check_provider_readiness(settings)
    active = [name for name, ok in readiness.items() if ok]
    inactive = [name for name, ok in readiness.items() if not ok]
    logger.info(
        "Free-tier LLM providers active: %s | skipped (missing key): %s",
        active or "none",
        inactive or "none",
    )
    if not readiness["openrouter"]:
        logger.warning(
            "OPENROUTER_API_KEY is missing or blank in .env; OpenRouter free fallback models are disabled."
        )


def build_all_provider_endpoints(settings: Settings) -> dict[str, ProviderConfig]:
    """Register all configured OpenAI-compatible free-tier endpoints (no Groq)."""
    _log_startup_providers(settings)
    registry: dict[str, ProviderConfig] = {}

    if is_configured_api_key(settings.nvidia_api_key):
        n_key = settings.nvidia_api_key  # type: ignore[arg-type]
        registry["nvidia_primary"] = ProviderConfig(
            name="nvidia_primary",
            api_key=n_key,
            model=settings.nvidia_primary_model,
            base_url=settings.nvidia_base_url,
            timeout_seconds=60.0,
            max_retries=1,
            fail_fast_on_402=True,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )
        registry["nvidia_secondary"] = ProviderConfig(
            name="nvidia_secondary",
            api_key=n_key,
            model=settings.nvidia_secondary_model,
            base_url=settings.nvidia_base_url,
            timeout_seconds=45.0,
            max_retries=2,
            fail_fast_on_402=True,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )
        registry["nvidia_fallback"] = ProviderConfig(
            name="nvidia_fallback",
            api_key=n_key,
            model=settings.nvidia_fallback_model,
            base_url=settings.nvidia_base_url,
            timeout_seconds=45.0,
            max_retries=2,
            fail_fast_on_402=True,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )

    if is_configured_api_key(settings.gemini_api_key):
        g_key = settings.gemini_api_key  # type: ignore[arg-type]
        registry["gemini_lite"] = ProviderConfig(
            name="gemini_lite",
            api_key=g_key,
            model=settings.gemini_lite_model,
            base_url=settings.gemini_base_url,
            timeout_seconds=30.0,
            max_retries=1,
            fail_fast_on_402=True,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )
        registry["gemini_fast"] = ProviderConfig(
            name="gemini_fast",
            api_key=g_key,
            model=settings.gemini_fast_model or FAST_GEMINI_PRIMARY,
            base_url=settings.gemini_base_url,
            timeout_seconds=30.0,
            max_retries=2,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )
        registry["gemini_helium"] = ProviderConfig(
            name="gemini_helium",
            api_key=g_key,
            model=settings.gemini_model or EXTRACTION_GEMINI_PRIMARY,
            base_url=settings.gemini_base_url,
            timeout_seconds=45.0,
            max_retries=1,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )
        registry["gemini_hydrogen"] = ProviderConfig(
            name="gemini_hydrogen",
            api_key=g_key,
            model=settings.gemini_fallback_model or EXTRACTION_GEMINI_FALLBACK,
            base_url=settings.gemini_base_url,
            timeout_seconds=60.0,
            max_retries=1,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )

    if is_configured_api_key(settings.mistral_api_key):
        m_key = settings.mistral_api_key  # type: ignore[arg-type]
        registry["mistral_small"] = ProviderConfig(
            name="mistral_small",
            api_key=m_key,
            model=settings.mistral_small_model,
            base_url=settings.mistral_base_url,
            timeout_seconds=30.0,
            max_retries=2,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )
        registry["mistral_large"] = ProviderConfig(
            name="mistral_large",
            api_key=m_key,
            model=settings.mistral_large_model,
            base_url=settings.mistral_base_url,
            timeout_seconds=60.0,
            max_retries=1,
            fail_fast_on_429=True,
            fail_fast_on_404=True,
        )

    if is_configured_api_key(settings.openrouter_api_key):
        o_key = settings.openrouter_api_key  # type: ignore[arg-type]
        or_specs = (
            ("openrouter_qwen", settings.openrouter_qwen_model, 45.0, 1),
            ("openrouter_qwen_coder", settings.openrouter_qwen_coder_model, 45.0, 1),
            ("openrouter_mistral", settings.openrouter_mistral_model, 45.0, 1),
            ("openrouter_nemotron", settings.openrouter_nemotron_model, 60.0, 1),
        )
        for name, model, timeout_s, retries in or_specs:
            registry[name] = ProviderConfig(
                name=name,
                api_key=o_key,
                model=model,
                base_url=settings.openrouter_base_url,
                extra_headers=dict(OPENROUTER_DEFAULT_HEADERS),
                timeout_seconds=timeout_s,
                max_retries=retries,
                fail_fast_on_429=True,
                fail_fast_on_404=True,
            )

    return registry


FAST_PROFILE_ORDER: tuple[str, ...] = (
    "nvidia_secondary",
    "nvidia_fallback",
    "nvidia_primary",
    "openrouter_nemotron",
    "gemini_lite",
    "gemini_fast",
)
DEEP_PROFILE_ORDER: tuple[str, ...] = (
    "nvidia_primary",
    "nvidia_secondary",
    "nvidia_fallback",
    "openrouter_nemotron",
    "gemini_lite",
    "gemini_fast",
    "gemini_helium",
    "gemini_hydrogen",
)


def build_interactive_providers(
    settings: Settings,
    tier: str = "fast",
    force_provider: str | None = None,
) -> list[ProviderConfig]:
    """Build ordered free-tier provider chain (no Groq).

    - ``tier="fast"``: ``gemini_fast`` -> ``mistral_small`` -> ``openrouter_qwen``
      -> ``openrouter_mistral`` -> ``gemini_helium`` -> ``openrouter_nemotron``
    - ``tier="deep"``: ``gemini_helium`` -> ``mistral_large`` -> ``openrouter_qwen``
      -> ``openrouter_qwen_coder`` -> ``gemini_hydrogen`` -> ``openrouter_nemotron``
    - ``force_provider``: return only that single active endpoint when specified.
    """
    registry = build_all_provider_endpoints(settings)
    if force_provider and force_provider in registry:
        return [registry[force_provider]]

    normalized = (tier or "fast").strip().lower()
    order = DEEP_PROFILE_ORDER if normalized == "deep" else FAST_PROFILE_ORDER
    return [registry[name] for name in order if name in registry]


class _RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(
        self,
        requests_per_minute: int,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_interval = 60.0 / float(max(1, requests_per_minute))
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._last_request_at: float | None = None

    def wait(self) -> float:
        """Sleep only as long as needed to honor RPM; returns seconds slept."""
        with self._lock:
            now = self._clock()
            slept = 0.0
            if self._last_request_at is not None:
                elapsed = now - self._last_request_at
                remaining = self._min_interval - elapsed
                if remaining > 0.0:
                    self._sleep(remaining)
                    slept = remaining
                    now = self._clock()
            self._last_request_at = now
            return slept


class SQLiteLLMCache:
    """Persistent WAL-mode SQLite response cache for free-tier quota preservation."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                request_json TEXT NOT NULL,
                response_text TEXT NOT NULL,
                usage_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, cache_key: str) -> LLMResponse | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT provider, model, response_text, usage_json, created_at_utc
                FROM llm_cache WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        provider, model, response_text, usage_json, created_at = row
        try:
            usage = json.loads(usage_json) if usage_json else {}
        except json.JSONDecodeError:
            usage = {}
        return LLMResponse(
            content=response_text,
            provider=provider,
            model=model,
            cached=True,
            cache_key=cache_key,
            attempts=0,
            fallback_used=False,
            usage={str(k): int(v) for k, v in usage.items() if isinstance(v, (int, float))},
            latency_ms=0.0,
            created_at_utc=created_at,
        )

    def put(
        self,
        cache_key: str,
        provider: str,
        model: str,
        request_payload: dict[str, Any],
        response_text: str,
        usage: dict[str, int],
        created_at_utc: str,
    ) -> None:
        req_json = json.dumps(request_payload, sort_keys=True, ensure_ascii=False)
        usage_json = json.dumps(usage, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, provider, model, request_json, response_text,
                    usage_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cache_key, provider, model, req_json, response_text, usage_json, created_at_utc),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _compute_cache_key(
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    response_format: dict[str, Any] | None,
    prompt_version: str,
    model_scope: str | None = None,
) -> str:
    norm_messages = [
        {
            "role": str(m.get("role", "")).strip(),
            "content": re.sub(r"\s+", " ", str(m.get("content", "")).strip()),
        }
        for m in messages
    ]
    payload: dict[str, Any] = {
        "messages": norm_messages,
        "temperature": round(float(temperature), 4),
        "max_tokens": int(max_tokens),
        "response_format": response_format,
        "prompt_version": prompt_version,
    }
    if model_scope is not None:
        payload["model_scope"] = model_scope
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _extract_status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _extract_retry_after(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(raw)
        return min(max(val, 0.0), 60.0)
    except (TypeError, ValueError):
        return None


def _is_retryable_error(exc: Exception) -> bool:
    status = _extract_status_code(exc)
    if status is not None:
        return status in _RETRYABLE_STATUS_CODES
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("ratelimit", "timeout", "connection", "internalserver", "unavailable")):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return False


def _default_openai_client_factory(provider: ProviderConfig, timeout: float) -> Any:
    """Create an OpenAI-compatible SDK client for Gemini, Groq, or OpenRouter."""
    from openai import OpenAI

    kwargs: dict[str, Any] = {
        "api_key": provider.api_key.get_secret_value(),
        "base_url": provider.base_url,
        "timeout": timeout,
        "max_retries": 0,  # Retries and fallback are managed explicitly here
    }
    if provider.extra_headers:
        kwargs["default_headers"] = provider.extra_headers
    return OpenAI(**kwargs)


_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output (strips <think> blocks and Markdown fences)."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}.")
    return parsed


class FreeTierLLMClient:
    """Unified free-tier LLM client with caching, rate limiting, retries, and fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        providers: list[ProviderConfig] | None = None,
        cache_path: Path | None = None,
        client_factory: Callable[[ProviderConfig, float], Any] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        base_backoff_seconds: float = 1.5,
        max_backoff_seconds: float = 30.0,
        jitter_ratio: float = 0.2,
    ) -> None:
        self.settings = settings or get_settings()
        self.providers = (
            list(providers) if providers is not None else build_default_providers(self.settings)
        )
        self.cache = SQLiteLLMCache(cache_path or self.settings.resolved_llm_cache_path)
        self._client_factory = client_factory or _default_openai_client_factory
        self._sdk_clients: dict[str, Any] = {}
        self._rate_limiters: dict[str, _RateLimiter] = {
            p.name: _RateLimiter(
                requests_per_minute=self.settings.llm_requests_per_minute,
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
            )
            for p in self.providers
        }
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._jitter_ratio = jitter_ratio

    @property
    def configured_provider_names(self) -> list[str]:
        return [p.name for p in self.providers]

    def _get_sdk_client(
        self,
        provider: ProviderConfig,
        timeout_seconds: float | None = None,
    ) -> Any:
        effective_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self.settings.llm_timeout_seconds)
        )
        key = (
            provider.name
            if timeout_seconds is None
            else f"{provider.name}@{effective_timeout:.2f}"
        )
        if key not in self._sdk_clients:
            self._sdk_clients[key] = self._client_factory(provider, effective_timeout)
        return self._sdk_clients[key]

    def _compute_backoff(self, attempt_idx: int, exc: Exception) -> float:
        retry_after = _extract_retry_after(exc)
        if retry_after is not None:
            return retry_after
        exp = min(self._base_backoff * (2 ** attempt_idx), self._max_backoff)
        if self._jitter_ratio > 0:
            jitter = exp * self._jitter_ratio * random.random()
            return min(exp + jitter, self._max_backoff)
        return exp

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int = 1200,
        response_format: dict[str, Any] | None = None,
        prompt_version: str = "v1",
        use_cache: bool = True,
        include_model_in_cache_key: bool = False,
        max_retries: int | None = None,
        timeout_seconds: float | None = None,
        first_attempt_timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Execute a chat completion with SQLite caching, RPM throttling, retry, and fallback."""
        model_scope = (
            f"{self.providers[0].name}:{self.providers[0].model}"
            if (include_model_in_cache_key and self.providers)
            else None
        )
        cache_key = _compute_cache_key(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            prompt_version=prompt_version,
            model_scope=model_scope,
        )

        if use_cache:
            hit = self.cache.get(cache_key)
            if hit is not None:
                logger.debug("LLM cache hit (%s via %s/%s)", cache_key[:10], hit.provider, hit.model)
                return hit

        if not self.providers:
            raise NoConfiguredProviderError(
                "No free-tier LLM API key configured. Set GEMINI_API_KEY, GROQ_API_KEY, "
                "or OPENROUTER_API_KEY in .env (placeholder 'your_*' values are ignored)."
            )

        provider_errors: dict[str, str] = {}
        total_attempts = 0

        for p_idx, provider in enumerate(self.providers):
            limiter = self._rate_limiters[provider.name]
            fallback_used = p_idx > 0
            effective_max_tokens = max_tokens
            active_response_format = response_format
            effective_max_retries = (
                max(0, int(max_retries))
                if max_retries is not None
                else (
                    max(0, int(provider.max_retries))
                    if provider.max_retries is not None
                    else self.settings.llm_max_retries
                )
            )
            provider_timeout = (
                timeout_seconds
                if timeout_seconds is not None
                else provider.timeout_seconds
            )

            for attempt in range(effective_max_retries + 1):
                total_attempts += 1
                limiter.wait()
                attempt_timeout = (
                    first_attempt_timeout_seconds
                    if (attempt == 0 and first_attempt_timeout_seconds is not None)
                    else provider_timeout
                )
                sdk_client = self._get_sdk_client(provider, timeout_seconds=attempt_timeout)
                req_kwargs: dict[str, Any] = {
                    "model": provider.model,
                    "messages": messages,
                    "max_tokens": effective_max_tokens,
                }
                # Gemini Helium rejects or disallows temperature / top_p / top_k sampling params
                if not is_gemini_helium_model(provider.model):
                    req_kwargs["temperature"] = temperature
                    if top_p is not None:
                        req_kwargs["top_p"] = top_p
                    if top_k is not None:
                        req_kwargs["extra_body"] = {"top_k": top_k}
                if active_response_format is not None:
                    req_kwargs["response_format"] = active_response_format

                t0 = self._clock()
                try:
                    raw = sdk_client.chat.completions.create(**req_kwargs)
                    latency_ms = max(0.0, (self._clock() - t0) * 1000.0)
                    choice = raw.choices[0]
                    content = (choice.message.content or "").strip()
                    finish_reason = getattr(choice, "finish_reason", None)
                    if not content:
                        if (
                            finish_reason == "length"
                            and effective_max_tokens < 16384
                            and attempt < effective_max_retries
                        ):
                            next_budget = min(effective_max_tokens * 2, 16384)
                            logger.warning(
                                "%s/%s exhausted max_tokens=%d before emitting content "
                                "(likely thinking tokens); retrying with max_tokens=%d.",
                                provider.name,
                                provider.model,
                                effective_max_tokens,
                                next_budget,
                            )
                            effective_max_tokens = next_budget
                            continue
                        raise LLMClientError(
                            f"{provider.name} returned empty content (finish_reason={finish_reason})."
                        )

                    # Do not cache or accept truncated JSON responses; retry with larger budget.
                    if (
                        finish_reason == "length"
                        and active_response_format is not None
                        and effective_max_tokens < 16384
                        and attempt < effective_max_retries
                    ):
                        next_budget = min(effective_max_tokens * 2, 16384)
                        logger.warning(
                            "%s/%s truncated structured JSON at max_tokens=%d; retrying with max_tokens=%d.",
                            provider.name,
                            provider.model,
                            effective_max_tokens,
                            next_budget,
                        )
                        effective_max_tokens = next_budget
                        continue

                    usage_obj = getattr(raw, "usage", None)
                    usage: dict[str, int] = {}
                    if usage_obj is not None:
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            val = getattr(usage_obj, key, None)
                            if isinstance(val, int):
                                usage[key] = val

                    created_at = datetime.now(timezone.utc).isoformat()
                    if use_cache and finish_reason != "length":
                        self.cache.put(
                            cache_key=cache_key,
                            provider=provider.name,
                            model=provider.model,
                            request_payload={
                                "messages": messages,
                                "temperature": temperature,
                                "max_tokens": max_tokens,
                                "response_format": response_format,
                                "prompt_version": prompt_version,
                            },
                            response_text=content,
                            usage=usage,
                            created_at_utc=created_at,
                        )
                    return LLMResponse(
                        content=content,
                        provider=provider.name,
                        model=provider.model,
                        cached=False,
                        cache_key=cache_key,
                        attempts=total_attempts,
                        fallback_used=fallback_used,
                        usage=usage,
                        latency_ms=round(latency_ms, 2),
                        created_at_utc=created_at,
                    )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    # If provider rejects response_format parameter, retry once without it
                    if (
                        active_response_format is not None
                        and _extract_status_code(exc) == 400
                        and "response_format" in str(exc).lower()
                    ):
                        logger.warning(
                            "%s rejected response_format; retrying without it.",
                            provider.name,
                        )
                        active_response_format = None
                        continue
                    status_code = _extract_status_code(exc)
                    if status_code == 402 and provider.fail_fast_on_402:
                        provider_errors[provider.name] = err_msg
                        logger.warning(
                            "402 payment required on %s/%s; immediate failover to next provider (0 retries on 402).",
                            provider.name,
                            provider.model,
                        )
                        break
                    if status_code == 429 and provider.fail_fast_on_429:
                        provider_errors[provider.name] = err_msg
                        logger.warning(
                            "429 rate limit on %s/%s; immediate failover to next provider (0 retries on 429).",
                            provider.name,
                            provider.model,
                        )
                        break
                    if status_code == 404 and provider.fail_fast_on_404:
                        provider_errors[provider.name] = err_msg
                        logger.warning(
                            "404 model unavailable on %s/%s; immediate failover to next provider (0 retries on 404).",
                            provider.name,
                            provider.model,
                        )
                        break
                    retryable = _is_retryable_error(exc)
                    if retryable and attempt < effective_max_retries:
                        wait_s = self._compute_backoff(attempt, exc)
                        if provider_timeout is not None or first_attempt_timeout_seconds is not None:
                            wait_s = min(wait_s, 3.0)
                        logger.warning(
                            "Transient error from %s/%s (attempt %d/%d): %s. Backing off %.2fs.",
                            provider.name,
                            provider.model,
                            attempt + 1,
                            effective_max_retries + 1,
                            err_msg,
                            wait_s,
                        )
                        self._sleep(wait_s)
                        continue
                    provider_errors[provider.name] = err_msg
                    logger.warning(
                        "Provider %s/%s failed (%s); falling back to next provider.",
                        provider.name,
                        provider.model,
                        err_msg,
                    )
                    break

        raise AllProvidersFailedError(
            f"All configured free-tier LLM providers failed: {provider_errors}",
            provider_errors=provider_errors,
        )

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        prompt_version: str = "v1",
        use_cache: bool = True,
        include_model_in_cache_key: bool = False,
        max_retries: int | None = None,
        timeout_seconds: float | None = None,
        first_attempt_timeout_seconds: float | None = None,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.generate(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_version=prompt_version,
            use_cache=use_cache,
            include_model_in_cache_key=include_model_in_cache_key,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            first_attempt_timeout_seconds=first_attempt_timeout_seconds,
        )

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1800,
        prompt_version: str = "v1",
        use_cache: bool = True,
    ) -> tuple[T, LLMResponse]:
        """Request JSON output and validate strictly against a Pydantic v2 schema."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = self.generate(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            prompt_version=prompt_version,
            use_cache=use_cache,
        )
        obj = extract_json_object(response.content)
        validated = schema.model_validate(obj)
        return validated, response

    def close(self) -> None:
        self.cache.close()

    def __enter__(self) -> "FreeTierLLMClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
