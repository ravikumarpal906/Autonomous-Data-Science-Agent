"""Unified LLM helper with Anthropic, OpenAI, and offline mock support.

Tracks token usage and estimated USD cost per call so the Supervisor can enforce
budget limits in plain Python (Part 8.3 Rule 8, Part 13.1).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_FAST_MODEL,
    ANTHROPIC_MODEL,
    GEMINI_API_KEY,
    GEMINI_BASE_URL,
    GEMINI_FAST_MODEL,
    GEMINI_MODEL,
    LANGSMITH_TRACING,
    OPENAI_API_KEY,
    OPENAI_FAST_MODEL,
    OPENAI_MODEL,
    resolve_llm_provider,
)

T = TypeVar("T", bound=BaseModel)

# Approximate USD per 1M tokens (input, output) for cost tracking
PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "claude-sonnet-4-20250514": (3.0, 15.0),
    "claude-3-5-haiku-latest": (0.8, 4.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.0),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.0),
    "mock": (0.0, 0.0),
}

try:
    if LANGSMITH_TRACING:
        from langsmith import traceable  # type: ignore
    else:
        def traceable(*args, **kwargs):  # type: ignore
            def decorator(fn):
                return fn
            return decorator
except Exception:
    def traceable(*args, **kwargs):  # type: ignore
        def decorator(fn):
            return fn
        return decorator


@dataclass
class LLMResult:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    model: str = "mock"
    provider: str = "mock"


def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    in_price, out_price = PRICING_PER_1M.get(model, (1.0, 3.0))
    return round((tokens_in / 1_000_000.0) * in_price + (tokens_out / 1_000_000.0) * out_price, 6)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    m = re.search(r"```(?:json|python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return cleaned


def _extract_json_object(text: str) -> str:
    cleaned = _strip_code_fences(text)
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _call_anthropic(system: str, user: str, max_tokens: int, temperature: float, fast: bool) -> LLMResult:
    from anthropic import Anthropic  # lazy import

    client = Anthropic(api_key=ANTHROPIC_API_KEY)
    model = ANTHROPIC_FAST_MODEL if fast else ANTHROPIC_MODEL

    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = resp.content[0].text
            usage = getattr(resp, "usage", None)
            tok_in = int(getattr(usage, "input_tokens", 0) or 0)
            tok_out = int(getattr(usage, "output_tokens", 0) or 0)
            return LLMResult(
                text=text,
                tokens_in=tok_in,
                tokens_out=tok_out,
                cost_usd=_estimate_cost(model, tok_in, tok_out),
                model=model,
                provider="anthropic",
            )
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Anthropic call failed after 3 attempts: {last_exc}")


def _call_openai_compatible(
    api_key: str,
    model: str,
    provider_name: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    base_url: Optional[str] = None,
) -> LLMResult:
    try:
        from openai import OpenAI  # lazy import
    except ModuleNotFoundError:
        OpenAI = None  # type: ignore[assignment]

    last_exc: Optional[Exception] = None
    if OpenAI is not None:
        client_kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                text = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                tok_in = int(getattr(usage, "prompt_tokens", 0) or 0)
                tok_out = int(getattr(usage, "completion_tokens", 0) or 0)
                return LLMResult(
                    text=text,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    cost_usd=_estimate_cost(model, tok_in, tok_out),
                    model=model,
                    provider=provider_name,
                )
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"{provider_name} call failed after 3 attempts: {last_exc}")

    # Pure-HTTP fallback when `openai` package is not installed
    import requests

    endpoint = (base_url or "https://api.openai.com/v1/").rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    for attempt in range(3):
        try:
            r = requests.post(endpoint, headers=headers, json=body, timeout=60)
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            tok_in = int(usage.get("prompt_tokens", 0) or 0)
            tok_out = int(usage.get("completion_tokens", 0) or 0)
            return LLMResult(
                text=text,
                tokens_in=tok_in,
                tokens_out=tok_out,
                cost_usd=_estimate_cost(model, tok_in, tok_out),
                model=model,
                provider=provider_name,
            )
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{provider_name} call failed after 3 attempts: {last_exc}")


def _call_openai(system: str, user: str, max_tokens: int, temperature: float, fast: bool) -> LLMResult:
    model = OPENAI_FAST_MODEL if fast else OPENAI_MODEL
    return _call_openai_compatible(
        api_key=OPENAI_API_KEY,
        model=model,
        provider_name="openai",
        system=system,
        user=user,
        max_tokens=max_tokens,
        temperature=temperature,
    )


def _call_gemini(system: str, user: str, max_tokens: int, temperature: float, fast: bool) -> LLMResult:
    model = GEMINI_FAST_MODEL if fast else GEMINI_MODEL
    return _call_openai_compatible(
        api_key=GEMINI_API_KEY,
        model=model,
        provider_name="gemini",
        system=system,
        user=user,
        max_tokens=max_tokens,
        temperature=temperature,
        base_url=GEMINI_BASE_URL,
    )


@traceable(name="ask_llm")
def ask_llm_detailed(
    system: str,
    user: str,
    max_tokens: int = 2000,
    temperature: float = 0.0,
    fast: bool = False,
    provider: Optional[str] = None,
) -> LLMResult:
    """Call the configured LLM and return text plus token/cost metadata."""
    active = provider or resolve_llm_provider()
    if active == "anthropic":
        return _call_anthropic(system, user, max_tokens, temperature, fast)
    if active == "openai":
        return _call_openai(system, user, max_tokens, temperature, fast)
    if active == "gemini":
        return _call_gemini(system, user, max_tokens, temperature, fast)
    # Mock mode: deterministic minimal reply; agents provide rich offline fallback logic
    return LLMResult(
        text="MOCK_MODE_ACTIVE",
        tokens_in=0,
        tokens_out=0,
        cost_usd=0.0,
        model="mock",
        provider="mock",
    )


def ask_llm(
    system: str,
    user: str,
    max_tokens: int = 2000,
    temperature: float = 0.0,
    fast: bool = False,
) -> str:
    """Simple helper matching Appendix A.1."""
    return ask_llm_detailed(system, user, max_tokens=max_tokens, temperature=temperature, fast=fast).text


def ask_llm_json(
    system: str,
    user: str,
    schema_cls: Type[T],
    max_tokens: int = 2000,
    temperature: float = 0.0,
    fast: bool = False,
    max_retries: int = 2,
) -> Tuple[Optional[T], Dict[str, Any]]:
    """Ask the LLM for strict JSON and validate it with Pydantic (max_retries=2)."""
    stats = {"llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "provider": resolve_llm_provider()}
    if stats["provider"] == "mock":
        return None, stats

    prompt = user
    for attempt in range(max_retries + 1):
        res = ask_llm_detailed(system, prompt, max_tokens=max_tokens, temperature=temperature, fast=fast)
        stats["llm_calls"] += 1
        stats["tokens_in"] += res.tokens_in
        stats["tokens_out"] += res.tokens_out
        stats["cost_usd"] = round(stats["cost_usd"] + res.cost_usd, 6)
        raw = _extract_json_object(res.text)
        try:
            data = json.loads(raw)
            parsed = schema_cls.model_validate(data)
            return parsed, stats
        except (json.JSONDecodeError, ValidationError) as exc:
            prompt = (
                f"{user}\n\nYour previous reply was invalid JSON ({exc}). "
                "Return ONLY valid JSON matching the requested schema, with no extra text."
            )
    return None, stats
