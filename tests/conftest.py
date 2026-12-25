"""Shared pytest fixtures: keep the test suite strictly offline."""

from __future__ import annotations

import pytest

_PROVIDER_ENV_VARS = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "GROQ_API_KEY",
    "GROQ_BASE_URL",
    "GROQ_MODEL",
    "LLM_FALLBACK_API_KEY",
    "LLM_FALLBACK_BASE_URL",
    "LLM_FALLBACK_MODEL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
)


@pytest.fixture(autouse=True)
def _offline_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear provider/tracing credentials so tests never call external services."""
    for key in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(key, raising=False)
