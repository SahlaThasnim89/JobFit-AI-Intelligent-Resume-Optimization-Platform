"""Shared pytest fixtures: keep the test suite strictly offline and DB-isolated."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

import services.profile_service as profile_service
from models.job_model import Base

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


@pytest.fixture(autouse=True)
def isolated_profile_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give every test an isolated temporary SQLite DB for CandidateProfile storage."""
    db_path = tmp_path / "test_jobfit.db"
    sync_engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(sync_engine)
    sync_engine.dispose()

    async_engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path.as_posix()}",
        poolclass=NullPool,
    )
    session_factory = async_sessionmaker(
        async_engine, class_=AsyncSession, expire_on_commit=False
    )
    monkeypatch.setattr(profile_service, "AsyncSessionLocal", session_factory)
    monkeypatch.setattr(profile_service, "_profile_schema_ready", False)
    return db_path
