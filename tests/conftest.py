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
    "AGENT_CHECKPOINT_DB_PATH",
)


@pytest.fixture(autouse=True)
def _offline_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear provider/tracing credentials and use in-memory checkpoints in tests."""
    for key in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AGENT_CHECKPOINT_BACKEND", "memory")
