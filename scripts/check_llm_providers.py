"""Ping all configured free-tier LLM providers (Gemini, Mistral, OpenRouter).

Uses the standard OpenAI-compatible SDK with each provider's `base_url` and
per-model timeouts (no Groq). Prints a clean table:
    Provider | Model | Status | Latency (s)

Run:
    python scripts/check_llm_providers.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openai import OpenAI

from src.config import get_settings
from src.llm.client import (
    build_all_provider_endpoints,
    check_provider_readiness,
    is_gemini_helium_model,
)


def _family(name: str) -> str:
    if name.startswith("nvidia"):
        return "nvidia"
    if name.startswith("gemini"):
        return "gemini"
    if name.startswith("mistral"):
        return "mistral"
    if name.startswith("openrouter"):
        return "openrouter"
    return name


def main() -> int:
    settings = get_settings()
    readiness = check_provider_readiness(settings)
    print("=== Provider Key Readiness (secrets masked) ===")
    for fam in ("nvidia", "gemini", "mistral", "openrouter"):
        print(f"  {fam.upper() if fam == 'nvidia' else fam.capitalize():<12}: {'Ready' if readiness.get(fam) else 'Missing Key'}")

    registry = build_all_provider_endpoints(settings)
    if not registry:
        print("\nNo configured providers found in .env.")
        return 1

    print("\n=== Live Provider Ping Table (prompt='Reply with OK', 0 retries) ===")
    print(f"{'Provider':<24} | {'Model':<46} | {'Status':<18} | {'Latency (s)':>11}")
    print("-" * 108)

    family_ok: dict[str, bool] = {fam: False for fam, ok in readiness.items() if ok}
    for name, p in registry.items():
        timeout = float(p.timeout_seconds or 30.0)
        client_kwargs = {
            "api_key": p.api_key.get_secret_value(),
            "base_url": p.base_url,
            "timeout": timeout,
            "max_retries": 0,
        }
        if p.extra_headers:
            client_kwargs["default_headers"] = p.extra_headers
        client = OpenAI(**client_kwargs)

        # Gemini Helium counts internal thinking tokens inside max_tokens
        max_tok = 512 if is_gemini_helium_model(p.model) else 64
        req_kwargs = {
            "model": p.model,
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "max_tokens": max_tok,
        }
        if not is_gemini_helium_model(p.model):
            req_kwargs["temperature"] = 0.0

        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**req_kwargs)
            elapsed = time.perf_counter() - t0
            reply = (resp.choices[0].message.content or "").strip()
            status = "OK" if reply else "EMPTY"
            if reply:
                family_ok[_family(name)] = True
            print(f"{name:<24} | {p.model:<46} | {status:<18} | {elapsed:11.2f}")
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            code = getattr(exc, "status_code", None)
            status = f"HTTP {code}" if code else type(exc).__name__
            print(f"{name:<24} | {p.model:<46} | {status:<18} | {elapsed:11.2f}")

    print("\n=== Per-Family Verification ===")
    all_families_ok = True
    for fam, ok in family_ok.items():
        print(f"  {fam.capitalize():<12}: {'PASS (≥1 model OK)' if ok else 'FAIL (0 models OK)'}")
        if not ok:
            all_families_ok = False
    return 0 if any(family_ok.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
