import os
from typing import Dict, Optional

from openai import AsyncOpenAI


def _build_openrouter_headers() -> Optional[Dict[str, str]]:
    referer = os.environ.get("OPENROUTER_HTTP_REFERER")
    title = os.environ.get("OPENROUTER_X_TITLE")

    headers: Dict[str, str] = {}
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title

    return headers or None


def create_async_openai_client(timeout: float = 60.0) -> AsyncOpenAI:
    openai_key = os.environ.get("OPENAI_API_KEY")
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    openai_base_url = os.environ.get("OPENAI_BASE_URL")

    # Some deployments keep a placeholder OPENAI_API_KEY in env.
    # Treat angle-bracket placeholders as unset.
    if openai_key and openai_key.startswith("<") and openai_key.endswith(">"):
        openai_key = None

    # Prefer OpenRouter when available.
    api_key = openrouter_key or openai_key

    if not api_key:
        raise ValueError(
            "Please set OPENROUTER_API_KEY or OPENAI_API_KEY for LLM calls."
        )

    if openrouter_key:
        return AsyncOpenAI(
            api_key=openrouter_key,
            base_url=openai_base_url or "https://openrouter.ai/api/v1",
            default_headers=_build_openrouter_headers(),
            timeout=timeout,
        )

    return AsyncOpenAI(api_key=api_key, timeout=timeout)
