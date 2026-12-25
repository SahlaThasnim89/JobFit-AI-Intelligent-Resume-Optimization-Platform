"""Stateful LangGraph agent for grounded, claim-checked resume optimization.

Pipeline (5 nodes):

``parse_inputs`` -> ``analyze_gaps`` -> (``hitl_clarify``) -> ``tailor_resume``
-> ``critic_verify`` (-> bounded retries back to ``tailor_resume``)

* ``parse_inputs``     LLM-extracts strict ``ParsedJD`` and ``CandidateEvidence``.
* ``analyze_gaps``     Deterministic keyword + semantic scoring (no LLM calls).
* ``hitl_clarify``     Pauses via ``interrupt()`` when must-have gaps exist.
* ``tailor_resume``    Rewrites summary/bullets from verified evidence only.
* ``critic_verify``    Audits the rewrite; retries at most ``MAX_CRITIC_RETRIES``.

LLM access goes through an OpenAI-compatible client: DeepSeek is primary
(``DEEPSEEK_API_KEY``, ``https://api.deepseek.com``, ``deepseek-chat``) with
automatic fallback to Groq (``GROQ_API_KEY``) and a generic OpenAI-compatible
fallback (``LLM_FALLBACK_API_KEY`` / ``LLM_FALLBACK_BASE_URL`` /
``LLM_FALLBACK_MODEL``).

Tracing is emitted to Langfuse when ``LANGFUSE_PUBLIC_KEY`` is configured;
otherwise every span is a silent no-op.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, TypedDict, TypeVar

import aiosqlite
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel, ValidationError

from schemas.agent_schemas import (
    CandidateEvidence,
    CriticVerdict,
    GapAnalysis,
    ParsedJD,
    TailoredResumeOutput,
)

load_dotenv()

logger = logging.getLogger(__name__)

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.1-8b-instant"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_FALLBACK_MODEL = "gpt-4o-mini"

MAX_CRITIC_RETRIES = 2
SEMANTIC_MATCH_THRESHOLD = 0.80
DEFAULT_CHECKPOINT_DB_PATH = "jobfit.db"

TModel = TypeVar("TModel", bound=BaseModel)


class AgentLLMError(RuntimeError):
    """Raised when no configured LLM provider can produce valid structured output."""


# --------------------------------------------------------------------------- #
# Optional Langfuse tracing (graceful no-op when LANGFUSE_PUBLIC_KEY is unset)
# --------------------------------------------------------------------------- #


def _get_langfuse_client() -> Any | None:
    """Return a Langfuse client only when tracing credentials are present."""
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return None
    try:
        from langfuse import get_client

        return get_client()
    except Exception as exc:  # pragma: no cover - depends on optional install/config
        logger.debug("Langfuse tracing disabled: %s", exc)
        return None


@contextmanager
def trace_span(
    name: str,
    *,
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    as_type: str = "span",
) -> Iterator[Any | None]:
    """Create a Langfuse observation if configured; otherwise yield ``None``."""
    client = _get_langfuse_client()
    if client is None:
        yield None
        return
    try:
        span_cm = client.start_as_current_observation(
            name=name,
            as_type=as_type,
            input=input,
            metadata=metadata,
        )
    except Exception as exc:  # pragma: no cover - never fail the pipeline for tracing
        logger.debug("Langfuse span creation failed: %s", exc)
        yield None
        return
    with span_cm as span:
        yield span


def _span_update(span: Any | None, **kwargs: Any) -> None:
    if span is None:
        return
    try:
        span.update(**kwargs)
    except Exception as exc:  # pragma: no cover - best-effort tracing only
        logger.debug("Langfuse span update failed: %s", exc)


# --------------------------------------------------------------------------- #
# OpenAI-compatible LLM client (DeepSeek primary, fallback providers)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LLMProvider:
    name: str
    api_key: str
    base_url: str
    model: str


def get_llm_providers() -> list[LLMProvider]:
    """Return configured providers in priority order: DeepSeek, Groq, fallback."""
    providers: list[LLMProvider] = []

    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if deepseek_key:
        providers.append(
            LLMProvider(
                name="deepseek",
                api_key=deepseek_key,
                base_url=os.getenv("DEEPSEEK_BASE_URL") or DEEPSEEK_BASE_URL,
                model=os.getenv("DEEPSEEK_MODEL") or DEEPSEEK_MODEL,
            )
        )

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        providers.append(
            LLMProvider(
                name="groq",
                api_key=groq_key,
                base_url=os.getenv("GROQ_BASE_URL") or GROQ_BASE_URL,
                model=os.getenv("GROQ_MODEL") or GROQ_MODEL,
            )
        )

    fallback_key = os.getenv("LLM_FALLBACK_API_KEY", "").strip()
    if fallback_key:
        providers.append(
            LLMProvider(
                name="fallback",
                api_key=fallback_key,
                base_url=os.getenv("LLM_FALLBACK_BASE_URL") or OPENAI_BASE_URL,
                model=os.getenv("LLM_FALLBACK_MODEL") or OPENAI_FALLBACK_MODEL,
            )
        )

    return providers


def _schema_instruction(schema: type[BaseModel]) -> str:
    return (
        "Respond with ONLY a single JSON object (no markdown fences, no commentary) "
        "that validates against this JSON Schema. Use exactly these keys and no extra keys:\n"
        f"{json.dumps(schema.model_json_schema(), indent=2)}"
    )


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("LLM response did not contain a JSON object") from None
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


async def _completion(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        response = await client.chat.completions.create(
            **kwargs, response_format={"type": "json_object"}
        )
    except BadRequestError:
        # Some OpenAI-compatible gateways reject json_object mode; retry without it.
        response = await client.chat.completions.create(**kwargs)
    content = response.choices[0].message.content
    if not content:
        raise ValueError("LLM returned an empty response")
    return content


async def _call_provider_structured(
    provider: LLMProvider,
    schema: type[TModel],
    *,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
) -> TModel:
    schema_note = _schema_instruction(schema)
    base_messages: list[dict[str, str]] = [
        {"role": "system", "content": f"{system}\n\n{schema_note}"},
        {"role": "user", "content": user},
    ]
    messages = list(base_messages)
    last_error: Exception | None = None

    async with AsyncOpenAI(
        api_key=provider.api_key,
        base_url=provider.base_url,
        timeout=90.0,
        max_retries=1,
    ) as client:
        for attempt in range(2):
            content = await _completion(
                client,
                model=provider.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            try:
                return schema.model_validate(_extract_json_object(content))
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Invalid structured output from %s for %s (attempt %d): %s",
                    provider.name,
                    schema.__name__,
                    attempt + 1,
                    exc,
                )
                messages = [
                    *base_messages,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON failed validation: {exc}\n"
                            "Return ONLY a corrected JSON object that matches the schema."
                        ),
                    },
                ]
    if last_error is not None:
        raise last_error
    raise AgentLLMError(f"{provider.name} failed to produce {schema.__name__}")


async def call_structured(
    schema: type[TModel],
    *,
    system: str,
    user: str,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    span_name: str = "llm_call",
) -> TModel:
    """Call the first healthy provider and validate its JSON against ``schema``."""
    providers = get_llm_providers()
    if not providers:
        raise AgentLLMError(
            "No LLM provider configured. Set DEEPSEEK_API_KEY (preferred) or "
            "GROQ_API_KEY / LLM_FALLBACK_API_KEY."
        )

    errors: list[str] = []
    with trace_span(span_name, metadata={"schema": schema.__name__}) as span:
        for provider in providers:
            try:
                result = await _call_provider_structured(
                    provider,
                    schema,
                    system=system,
                    user=user,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as exc:
                errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
                logger.warning(
                    "LLM provider %s failed for %s: %s", provider.name, schema.__name__, exc
                )
                continue
            _span_update(
                span,
                output=result.model_dump(),
                metadata={"provider": provider.name, "model": provider.model},
            )
            return result

    raise AgentLLMError(
        f"All LLM providers failed for {schema.__name__}: " + " | ".join(errors)
    )


# --------------------------------------------------------------------------- #
# Deterministic gap scoring (keyword + semantic, no LLM)
# --------------------------------------------------------------------------- #

_PHRASE_SYNONYMS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bamazon web services\b"), "aws"),
    (re.compile(r"\bgoogle cloud platform\b"), "google cloud"),
    (re.compile(r"\bmicrosoft azure\b"), "azure"),
    (re.compile(r"\bnode\s*js\b"), "nodejs"),
    (re.compile(r"\breact\s*js\b"), "react"),
    (re.compile(r"\bvue\s*js\b"), "vue"),
    (re.compile(r"\bnext\s*js\b"), "nextjs"),
    (re.compile(r"\bci\s*cd\b"), "cicd"),
    (re.compile(r"\brest(?:ful)?\s+apis?\b"), "rest api"),
    (re.compile(r"\bgen\s*ai\b"), "generative ai"),
    (re.compile(r"\blarge language models?\b"), "llm"),
    (re.compile(r"\bllms\b"), "llm"),
    (re.compile(r"\bnatural language processing\b"), "nlp"),
]

_TOKEN_SYNONYMS: dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "golang": "go",
    "gcp": "google cloud",
    "ml": "machine learning",
    "dl": "deep learning",
    "db": "database",
    "dbs": "database",
    "databases": "database",
    "apis": "api",
    "restful": "rest",
    "llms": "llm",
    "genai": "generative ai",
    "reactjs": "react",
    "vuejs": "vue",
    "nextjs": "nextjs",
    "nodejs": "nodejs",
    "node": "nodejs",
}


def _canonical_phrase(text: str) -> str:
    """Lowercase, strip punctuation, and expand common skill aliases."""
    value = (text or "").casefold().strip()
    value = value.replace("c++", "cpp").replace("c#", "csharp").replace(".net", "dotnet")
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    if not value:
        return ""
    for pattern, replacement in _PHRASE_SYNONYMS:
        value = pattern.sub(replacement, value)
    value = re.sub(r"\s+", " ", value).strip()
    tokens = [_TOKEN_SYNONYMS.get(token, token) for token in value.split()]
    return " ".join(tokens).strip()


def _contains_phrase(haystack: str, needle: str) -> bool:
    if not haystack or not needle:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])"
    return re.search(pattern, haystack) is not None


def _semantic_similarity(requirement: str, canonical_chunks: list[str]) -> float:
    """Deterministic fuzzy similarity between one requirement and evidence chunks."""
    if not requirement or not canonical_chunks:
        return 0.0
    req_tokens = requirement.split()
    best = 0.0
    for chunk in canonical_chunks:
        if _contains_phrase(chunk, requirement):
            return 1.0
        chunk_tokens = chunk.split()
        if not chunk_tokens:
            continue
        token_scores = [
            max(
                SequenceMatcher(None, req_token, chunk_token).ratio()
                for chunk_token in chunk_tokens
            )
            for req_token in req_tokens
        ]
        best = max(best, sum(token_scores) / len(token_scores))
    return round(min(best, 1.0), 4)


def _clarifying_question(skill: str) -> str:
    return (
        f"Your resume shows no evidence of '{skill}', which the job lists as required. "
        f"Do you have hands-on experience with {skill}? If yes, describe where you used it "
        "(role or project and outcome); otherwise reply 'skip' to leave it out."
    )


def _score_gaps(
    parsed_jd: ParsedJD, evidence: CandidateEvidence
) -> tuple[float, float, GapAnalysis, list[str]]:
    """Compute deterministic keyword/semantic scores and identify real skill gaps."""
    evidence_chunks = [
        *evidence.verified_skills,
        *evidence.roles,
        *evidence.metrics,
        *evidence.projects,
    ]
    canonical_chunks = [_canonical_phrase(chunk) for chunk in evidence_chunks if chunk.strip()]
    canonical_chunks = [chunk for chunk in canonical_chunks if chunk]

    requirements: list[tuple[str, float, bool]] = []
    seen: set[str] = set()
    for skill, weight, is_must_have in (
        *((skill, 2.0, True) for skill in parsed_jd.must_have_skills),
        *((skill, 1.0, False) for skill in parsed_jd.nice_to_have_skills),
    ):
        canonical = _canonical_phrase(skill)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        requirements.append((skill, weight, is_must_have))

    total_weight = sum(weight for _, weight, _ in requirements)
    if total_weight == 0:
        gap = GapAnalysis(
            match_score=100,
            matched_items=[],
            missing_items=[],
            clarifying_questions=[],
        )
        return 100.0, 100.0, gap, []

    matched_items: list[str] = []
    missing_items: list[str] = []
    critical_gaps: list[str] = []
    clarifying_questions: list[str] = []
    keyword_weight = 0.0
    semantic_weighted = 0.0

    for skill, weight, is_must_have in requirements:
        canonical_skill = _canonical_phrase(skill)
        keyword_hit = any(
            _contains_phrase(chunk, canonical_skill) for chunk in canonical_chunks
        )
        similarity = 1.0 if keyword_hit else _semantic_similarity(canonical_skill, canonical_chunks)
        keyword_weight += weight if keyword_hit else 0.0
        semantic_weighted += weight * similarity
        if keyword_hit or similarity >= SEMANTIC_MATCH_THRESHOLD:
            matched_items.append(skill)
        else:
            missing_items.append(skill)
            if is_must_have:
                critical_gaps.append(skill)
                clarifying_questions.append(_clarifying_question(skill))

    keyword_score = round(100.0 * keyword_weight / total_weight, 2)
    semantic_score = round(100.0 * semantic_weighted / total_weight, 2)
    combined = int(round(0.6 * keyword_score + 0.4 * semantic_score))
    combined = max(0, min(100, combined))

    gap = GapAnalysis(
        match_score=combined,
        matched_items=matched_items,
        missing_items=missing_items,
        clarifying_questions=clarifying_questions,
    )
    return keyword_score, semantic_score, gap, critical_gaps


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

PARSED_JD_SYSTEM = (
    "You are an expert technical recruiter. Extract a structured job description. "
    "must_have_skills are non-negotiable requirements; nice_to_have_skills are preferred. "
    "Only include skills the job description explicitly requires or prefers; never invent. "
    "Keep each skill as a short name (e.g. 'Python', 'PostgreSQL', 'AWS'). "
    "Set experience_years to null when not stated. "
    "Use an empty list for location_constraints when none is stated."
)

EVIDENCE_SYSTEM = (
    "You are a meticulous resume auditor. Extract ONLY facts explicitly stated in the resume. "
    "Never infer, embellish, or invent skills, employers, titles, dates, projects, or metrics. "
    "verified_skills: only skills the resume demonstrates. "
    "roles: one entry per position, e.g. 'Backend Engineer at Acme (2021-2024)'. "
    "metrics: quantified achievements as stated, e.g. 'Reduced latency by 40%'. "
    "projects: named or clearly described projects. Use empty lists when nothing is present."
)

TAILOR_SYSTEM = (
    "You are an expert resume writer who never fabricates. Rewrite the candidate's resume "
    "content to target the job description using ONLY verified facts from the candidate evidence. "
    "Strict rules:\n"
    "1. Never introduce a skill, technology, employer, job title, project, or metric that is "
    "not present in the verified candidate evidence.\n"
    "2. Every number/metric in the output must come directly from the evidence; never invent, "
    "estimate, or round metrics.\n"
    "3. Mirror relevant job description keywords only when the candidate evidence supports them.\n"
    "4. summary: 2-4 sentences of professional positioning.\n"
    "5. tailored_bullets: 3-6 achievement bullets grounded in evidence.\n"
    "6. ats_keywords_added: only JD keywords that you actually incorporated and that are "
    "evidenced.\n"
    "7. Remove or reframe anything the critic rejected in the previous attempt."
)

CRITIC_SYSTEM = (
    "You are a strict claim-checking auditor. Compare the tailored resume output against the "
    "candidate's verified evidence, which is the sole source of truth. Audit the summary, every "
    "tailored bullet, and ats_keywords_added. Flag any skill, technology, tool, metric/number, "
    "employer, job title, or project that is not supported by the verified evidence. Do not flag "
    "generic phrasing or wording that adds no new facts. Set passed=true only when there are zero "
    "fabricated claims. Each item in fabricated_claims must quote the offending text. feedback "
    "must give concise, actionable instructions to remove or rephrase flagged claims."
)


def _jd_user_prompt(jd_text: str) -> str:
    return (
        'JOB DESCRIPTION:\n"""\n'
        f"{jd_text}\n"
        '"""\n\nExtract the ParsedJD JSON object.'
    )


def _resume_user_prompt(resume_text: str) -> str:
    return (
        'RESUME:\n"""\n'
        f"{resume_text}\n"
        '"""\n\nExtract the CandidateEvidence JSON object.'
    )


def _tailor_user_prompt(
    parsed_jd: ParsedJD,
    evidence: CandidateEvidence,
    gap: GapAnalysis,
    previous_output: dict[str, Any] | None,
    feedback: str | None,
) -> str:
    parts = [
        "PARSED JOB DESCRIPTION:",
        json.dumps(parsed_jd.model_dump(), indent=2),
        "\nVERIFIED CANDIDATE EVIDENCE (sole source of truth):",
        json.dumps(evidence.model_dump(), indent=2),
        "\nGAP ANALYSIS:",
        json.dumps(gap.model_dump(), indent=2),
        "\nTASK: Produce a tailored summary and bullets that target the role while using ONLY "
        "facts from the verified candidate evidence.",
    ]
    if previous_output and feedback:
        parts.extend(
            [
                "\nPREVIOUS ATTEMPT (rejected by the critic):",
                json.dumps(previous_output, indent=2),
                "\nCRITIC FEEDBACK:",
                feedback,
                "\nRewrite the output so every single claim is grounded in the verified "
                "candidate evidence and the critic's feedback is fully addressed.",
            ]
        )
    parts.append("\nReturn the TailoredResumeOutput JSON object.")
    return "\n".join(parts)


def _critic_user_prompt(
    parsed_jd: ParsedJD,
    evidence: CandidateEvidence,
    tailored: TailoredResumeOutput,
) -> str:
    return (
        "VERIFIED CANDIDATE EVIDENCE (sole source of truth):\n"
        f"{json.dumps(evidence.model_dump(), indent=2)}\n\n"
        "PARSED JOB DESCRIPTION:\n"
        f"{json.dumps(parsed_jd.model_dump(), indent=2)}\n\n"
        "TAILORED RESUME OUTPUT TO AUDIT:\n"
        f"{json.dumps(tailored.model_dump(), indent=2)}\n\n"
        "Audit every claim and return the CriticVerdict JSON object."
    )


# --------------------------------------------------------------------------- #
# Graph state & nodes
# --------------------------------------------------------------------------- #


async def extract_candidate_evidence(resume_text: str) -> CandidateEvidence:
    """Parse resume text into strict CandidateEvidence using the shared evidence prompt."""
    text = (resume_text or "").strip()
    if not text:
        raise ValueError("resume_text is required")
    with trace_span(
        "extract_candidate_evidence", input={"resume_chars": len(text)}
    ) as span:
        evidence = await call_structured(
            CandidateEvidence,
            system=EVIDENCE_SYSTEM,
            user=_resume_user_prompt(text),
            temperature=0.0,
            max_tokens=2048,
            span_name="llm_extract_evidence",
        )
        _span_update(span, output=evidence.model_dump())
    return evidence


class AgentState(TypedDict, total=False):
    job_description: str
    resume_text: str
    parsed_jd: dict[str, Any]
    candidate_evidence: dict[str, Any]
    keyword_score: float
    semantic_score: float
    gap_analysis: dict[str, Any]
    critical_gaps: list[str]
    clarified: bool
    clarification_response: Any
    tailored_resume: dict[str, Any]
    critic_verdict: dict[str, Any]
    retry_count: int
    status: str


async def parse_inputs(state: AgentState) -> AgentState:
    """Extract strict ParsedJD and CandidateEvidence via structured JSON outputs.

    When ``candidate_evidence`` is already present in the state (for example from
    the stored Master Candidate Profile), it is validated and reused instead of
    re-parsing resume text.
    """
    jd_text = (state.get("job_description") or "").strip()
    resume_text = (state.get("resume_text") or "").strip()
    precomputed = state.get("candidate_evidence") or None
    if not jd_text:
        raise ValueError("job_description is required")
    if precomputed is None and not resume_text:
        raise ValueError("resume_text or candidate_evidence is required")

    with trace_span(
        "parse_inputs",
        input={"job_description_chars": len(jd_text), "resume_chars": len(resume_text)},
    ) as span:
        if precomputed is not None:
            evidence = (
                precomputed
                if isinstance(precomputed, CandidateEvidence)
                else CandidateEvidence.model_validate(precomputed)
            )
            parsed_jd = await call_structured(
                ParsedJD,
                system=PARSED_JD_SYSTEM,
                user=_jd_user_prompt(jd_text),
                temperature=0.0,
                max_tokens=1536,
                span_name="llm_parse_jd",
            )
        else:
            parsed_jd, evidence = await asyncio.gather(
                call_structured(
                    ParsedJD,
                    system=PARSED_JD_SYSTEM,
                    user=_jd_user_prompt(jd_text),
                    temperature=0.0,
                    max_tokens=1536,
                    span_name="llm_parse_jd",
                ),
                extract_candidate_evidence(resume_text),
            )
        _span_update(
            span,
            output={
                "parsed_jd": parsed_jd.model_dump(),
                "candidate_evidence": evidence.model_dump(),
            },
        )

    return {
        "parsed_jd": parsed_jd.model_dump(),
        "candidate_evidence": evidence.model_dump(),
        "clarified": False,
        "clarification_response": None,
        "tailored_resume": {},
        "critic_verdict": {},
        "retry_count": 0,
        "status": "parsed",
    }


async def analyze_gaps(state: AgentState) -> AgentState:
    """Deterministically score keyword + semantic fit and identify real gaps."""
    parsed_jd = ParsedJD.model_validate(state["parsed_jd"])
    evidence = CandidateEvidence.model_validate(state["candidate_evidence"])

    with trace_span("analyze_gaps") as span:
        keyword_score, semantic_score, gap, critical_gaps = _score_gaps(parsed_jd, evidence)
        _span_update(
            span,
            output={
                "keyword_score": keyword_score,
                "semantic_score": semantic_score,
                "match_score": gap.match_score,
                "matched_items": gap.matched_items,
                "missing_items": gap.missing_items,
                "critical_gaps": critical_gaps,
            },
        )

    return {
        "keyword_score": keyword_score,
        "semantic_score": semantic_score,
        "gap_analysis": gap.model_dump(),
        "critical_gaps": critical_gaps,
        "status": "gaps_analyzed",
    }


_SKIP_RESPONSES = {
    "skip",
    "skip all",
    "skip these",
    "no",
    "none",
    "n/a",
    "na",
    "nothing",
    "pass",
    "no thanks",
    "not applicable",
}


def _is_skip_response(text: str) -> bool:
    normalized = re.sub(r"[^a-z/ ]", "", text.casefold()).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized in _SKIP_RESPONSES or normalized.startswith("skip")


def _collect_clarification(
    response: Any, critical_gaps: list[str]
) -> tuple[list[str], list[str]]:
    """Normalize user clarification input into confirmed skills and evidence notes."""
    if response is None:
        return [], []

    if isinstance(response, str):
        text = response.strip()
        if not text:
            return [], []
        confirmed = [
            gap
            for gap in critical_gaps
            if _contains_phrase(_canonical_phrase(text), _canonical_phrase(gap))
        ]
        notes = [] if _is_skip_response(text) else [text]
        return confirmed, notes

    if isinstance(response, dict):
        confirmed: list[str] = []
        notes: list[str] = []
        for key in ("confirmed_skills", "confirmed", "skills"):
            value = response.get(key)
            if isinstance(value, list):
                confirmed.extend(str(item).strip() for item in value if str(item).strip())
            elif isinstance(value, str) and value.strip():
                confirmed.append(value.strip())
        answers = response.get("answers")
        if isinstance(answers, dict):
            for skill, answer in answers.items():
                if isinstance(answer, bool):
                    if answer:
                        confirmed.append(str(skill))
                    continue
                answer_text = str(answer or "").strip()
                if not answer_text or _is_skip_response(answer_text):
                    continue
                confirmed.append(str(skill))
                notes.append(f"{skill}: {answer_text}")
        for key in ("notes", "clarifications", "experience", "message"):
            value = response.get(key)
            if isinstance(value, str) and value.strip():
                notes.append(value.strip())
            elif isinstance(value, list):
                notes.extend(str(item).strip() for item in value if str(item).strip())
        return confirmed, notes

    if isinstance(response, (list, tuple)):
        confirmed: list[str] = []
        notes: list[str] = []
        for item in response:
            item_confirmed, item_notes = _collect_clarification(item, critical_gaps)
            confirmed.extend(item_confirmed)
            notes.extend(item_notes)
        return confirmed, notes

    return _collect_clarification(str(response), critical_gaps)


def _apply_clarification(
    evidence: CandidateEvidence, critical_gaps: list[str], response: Any
) -> CandidateEvidence:
    """Merge user-confirmed skills and notes into candidate evidence (deduped by schema)."""
    confirmed, notes = _collect_clarification(response, critical_gaps)
    if not confirmed and not notes:
        return evidence
    return CandidateEvidence(
        verified_skills=[*evidence.verified_skills, *confirmed],
        roles=list(evidence.roles),
        metrics=list(evidence.metrics),
        projects=[
            *evidence.projects,
            *(f"Candidate confirmation: {note}" for note in notes),
        ],
    )


def _serializable_response(response: Any) -> Any:
    if isinstance(response, (str, list, dict, int, float, bool)) or response is None:
        return response
    return str(response)


async def hitl_clarify(state: AgentState) -> AgentState:
    """Pause via interrupt() so the user can confirm unlisted experience or skip gaps."""
    gap = GapAnalysis.model_validate(state["gap_analysis"])
    critical_gaps = list(state.get("critical_gaps") or [])
    payload = {
        "type": "clarification_required",
        "message": (
            "Some must-have requirements are not evidenced in the resume. Confirm any "
            "unlisted experience or skip to continue."
        ),
        "critical_gaps": critical_gaps,
        "questions": gap.clarifying_questions,
        "match_score": gap.match_score,
        "how_to_respond": (
            "Resume with a string, a list of confirmed skills, or an object such as "
            "{'confirmed_skills': [...], 'answers': {skill: answer}}."
        ),
    }

    # interrupt() must be the first effective action: this node is re-executed on resume.
    response = interrupt(payload)
    logger.info("hitl_clarify resumed for thread gaps=%s", critical_gaps)

    evidence = CandidateEvidence.model_validate(state["candidate_evidence"])
    updated = _apply_clarification(evidence, critical_gaps, response)

    return {
        "candidate_evidence": updated.model_dump(),
        "clarified": True,
        "clarification_response": _serializable_response(response),
        "status": "clarified",
    }


async def tailor_resume(state: AgentState) -> AgentState:
    """Rewrite summary and bullets using ONLY verified facts from CandidateEvidence."""
    parsed_jd = ParsedJD.model_validate(state["parsed_jd"])
    evidence = CandidateEvidence.model_validate(state["candidate_evidence"])
    gap = GapAnalysis.model_validate(state["gap_analysis"])
    retry_count = int(state.get("retry_count") or 0)
    previous_output = state.get("tailored_resume") or None
    verdict = state.get("critic_verdict") or {}
    feedback = verdict.get("feedback") if isinstance(verdict, dict) else None

    with trace_span(
        "tailor_resume",
        input={"retry_count": retry_count, "has_feedback": bool(previous_output and feedback)},
    ) as span:
        output = await call_structured(
            TailoredResumeOutput,
            system=TAILOR_SYSTEM,
            user=_tailor_user_prompt(
                parsed_jd,
                evidence,
                gap,
                previous_output if isinstance(previous_output, dict) else None,
                feedback if isinstance(feedback, str) else None,
            ),
            temperature=0.2,
            max_tokens=2048,
            span_name="llm_tailor_resume",
        )
        _span_update(span, output=output.model_dump())

    return {
        "tailored_resume": output.model_dump(),
        "status": "tailored",
    }


async def critic_verify(state: AgentState) -> AgentState:
    """Audit rewritten bullets against verified evidence; bound retries to 2."""
    parsed_jd = ParsedJD.model_validate(state["parsed_jd"])
    evidence = CandidateEvidence.model_validate(state["candidate_evidence"])
    tailored = TailoredResumeOutput.model_validate(state["tailored_resume"])
    retry_count = int(state.get("retry_count") or 0)

    with trace_span(
        "critic_verify", input={"retry_count": retry_count}
    ) as span:
        verdict = await call_structured(
            CriticVerdict,
            system=CRITIC_SYSTEM,
            user=_critic_user_prompt(parsed_jd, evidence, tailored),
            temperature=0.0,
            max_tokens=1536,
            span_name="llm_critic_verify",
        )
        _span_update(span, output=verdict.model_dump())

    next_retry = retry_count
    if verdict.passed:
        status = "completed"
    elif retry_count < MAX_CRITIC_RETRIES:
        next_retry = retry_count + 1
        status = "retrying"
    else:
        status = "max_retries_exceeded"

    return {
        "critic_verdict": verdict.model_dump(),
        "retry_count": next_retry,
        "status": status,
    }


# --------------------------------------------------------------------------- #
# Graph wiring & public helpers
# --------------------------------------------------------------------------- #


def _route_after_gaps(state: AgentState) -> str:
    critical_gaps = state.get("critical_gaps") or []
    if critical_gaps and not state.get("clarified", False):
        return "hitl_clarify"
    return "tailor_resume"


def _route_after_critic(state: AgentState) -> str:
    verdict = state.get("critic_verdict") or {}
    if verdict.get("passed"):
        return END
    if state.get("status") == "retrying":
        return "tailor_resume"
    return END


def build_agent_graph(checkpointer: MemorySaver | None = None) -> Any:
    """Build and compile the 5-node StateGraph with a MemorySaver checkpointer."""
    builder = StateGraph(AgentState)
    builder.add_node("parse_inputs", parse_inputs)
    builder.add_node("analyze_gaps", analyze_gaps)
    builder.add_node("hitl_clarify", hitl_clarify)
    builder.add_node("tailor_resume", tailor_resume)
    builder.add_node("critic_verify", critic_verify)

    builder.add_edge(START, "parse_inputs")
    builder.add_edge("parse_inputs", "analyze_gaps")
    builder.add_conditional_edges(
        "analyze_gaps",
        _route_after_gaps,
        {"hitl_clarify": "hitl_clarify", "tailor_resume": "tailor_resume"},
    )
    builder.add_edge("hitl_clarify", "analyze_gaps")
    builder.add_edge("tailor_resume", "critic_verify")
    builder.add_conditional_edges(
        "critic_verify",
        _route_after_critic,
        {"tailor_resume": "tailor_resume", END: END},
    )

    return builder.compile(checkpointer=checkpointer or MemorySaver())


agent_graph = build_agent_graph()


_sqlite_conn: aiosqlite.Connection | None = None
_sqlite_graph: Any | None = None
_graph_init_lock: asyncio.Lock | None = None


def _checkpoint_backend() -> str:
    backend = (os.getenv("AGENT_CHECKPOINT_BACKEND") or "sqlite").strip().lower()
    return backend if backend in {"sqlite", "memory"} else "sqlite"


def _checkpoint_db_path() -> str:
    configured = (os.getenv("AGENT_CHECKPOINT_DB_PATH") or "").strip()
    return configured or DEFAULT_CHECKPOINT_DB_PATH


async def _get_sqlite_graph() -> Any:
    """Lazily compile the graph with an AsyncSqliteSaver on the shared DB file."""
    global _sqlite_conn, _sqlite_graph, _graph_init_lock
    if _sqlite_graph is not None:
        return _sqlite_graph
    if _graph_init_lock is None:
        _graph_init_lock = asyncio.Lock()
    async with _graph_init_lock:
        if _sqlite_graph is None:
            conn = await aiosqlite.connect(_checkpoint_db_path())
            try:
                saver = AsyncSqliteSaver(conn)
                await saver.setup()
            except Exception:
                await conn.close()
                raise
            _sqlite_conn = conn
            _sqlite_graph = build_agent_graph(saver)
    return _sqlite_graph


async def get_checkpointer_graph() -> Any:
    """Return the active graph: SQLite-backed by default, in-memory when configured."""
    if _checkpoint_backend() == "memory":
        return agent_graph
    return await _get_sqlite_graph()


async def close_agent_checkpointer() -> None:
    """Close the SQLite checkpoint connection (threads remain persisted on disk)."""
    global _sqlite_conn, _sqlite_graph, _graph_init_lock
    conn = _sqlite_conn
    _sqlite_conn = None
    _sqlite_graph = None
    _graph_init_lock = None
    if conn is not None:
        await conn.close()


def _thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _summarize_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    interrupts = result.get("__interrupt__") or []
    clarification: Any = None
    if interrupts:
        first_interrupt = interrupts[0]
        clarification = getattr(first_interrupt, "value", first_interrupt)
    awaiting = bool(interrupts)

    return {
        "thread_id": thread_id,
        "status": "awaiting_clarification" if awaiting else result.get("status", "unknown"),
        "awaiting_clarification": awaiting,
        "clarification": clarification,
        "clarified": bool(result.get("clarified", False)),
        "parsed_jd": result.get("parsed_jd"),
        "candidate_evidence": result.get("candidate_evidence"),
        "gap_analysis": result.get("gap_analysis"),
        "keyword_score": result.get("keyword_score"),
        "semantic_score": result.get("semantic_score"),
        "critical_gaps": result.get("critical_gaps", []),
        "tailored_resume": result.get("tailored_resume") or None,
        "critic_verdict": result.get("critic_verdict") or None,
        "retry_count": result.get("retry_count", 0),
    }


async def run_resume_agent(
    job_description: str,
    resume_text: str | None = None,
    *,
    candidate_evidence: CandidateEvidence | dict[str, Any] | None = None,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Run the agent graph from the start for a new (or supplied) thread id.

    Provide either ``resume_text`` or pre-parsed ``candidate_evidence`` (e.g. from
    the stored Master Candidate Profile).
    """
    if not (job_description or "").strip():
        raise ValueError("job_description is required")
    initial_state: dict[str, Any] = {"job_description": job_description}
    if resume_text and resume_text.strip():
        initial_state["resume_text"] = resume_text
    if candidate_evidence is not None:
        evidence = (
            candidate_evidence
            if isinstance(candidate_evidence, CandidateEvidence)
            else CandidateEvidence.model_validate(candidate_evidence)
        )
        initial_state["candidate_evidence"] = evidence.model_dump()
    if "resume_text" not in initial_state and "candidate_evidence" not in initial_state:
        raise ValueError("resume_text or candidate_evidence is required")

    thread_id = thread_id or uuid.uuid4().hex
    graph = await get_checkpointer_graph()
    result = await graph.ainvoke(
        initial_state,
        config=_thread_config(thread_id),
    )
    return _summarize_result(result, thread_id)


async def resume_agent_with_clarification(
    thread_id: str,
    clarification: Any,
) -> dict[str, Any]:
    """Resume an interrupted run with the user's clarification response."""
    graph = await get_checkpointer_graph()
    result = await graph.ainvoke(
        Command(resume=clarification),
        config=_thread_config(thread_id),
    )
    return _summarize_result(result, thread_id)


async def analyze_job_fit(
    job_description: str,
    resume_text: str | None = None,
    *,
    candidate_evidence: CandidateEvidence | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run input parsing + deterministic gap analysis without resume generation.

    Provide either ``resume_text`` or pre-parsed ``candidate_evidence``.
    """
    if not (job_description or "").strip():
        raise ValueError("job_description is required")
    initial_state: dict[str, Any] = {"job_description": job_description}
    if resume_text and resume_text.strip():
        initial_state["resume_text"] = resume_text
    if candidate_evidence is not None:
        evidence = (
            candidate_evidence
            if isinstance(candidate_evidence, CandidateEvidence)
            else CandidateEvidence.model_validate(candidate_evidence)
        )
        initial_state["candidate_evidence"] = evidence.model_dump()
    if "resume_text" not in initial_state and "candidate_evidence" not in initial_state:
        raise ValueError("resume_text or candidate_evidence is required")

    parsed_state = await parse_inputs(initial_state)
    gap_state = await analyze_gaps(parsed_state)
    gap = gap_state["gap_analysis"]

    return {
        "status": "completed",
        "parsed_jd": parsed_state["parsed_jd"],
        "candidate_evidence": parsed_state["candidate_evidence"],
        "gap_analysis": gap,
        "match_score": gap["match_score"],
        "keyword_score": gap_state["keyword_score"],
        "semantic_score": gap_state["semantic_score"],
        "critical_gaps": gap_state["critical_gaps"],
    }


async def get_thread_snapshot(thread_id: str) -> dict[str, Any]:
    """Inspect a checkpointed thread: existence and pending clarification state."""
    graph = await get_checkpointer_graph()
    snapshot = await graph.aget_state(_thread_config(thread_id))
    interrupts = tuple(getattr(snapshot, "interrupts", ()) or ())
    clarification: Any = None
    if interrupts:
        first_interrupt = interrupts[0]
        clarification = getattr(first_interrupt, "value", first_interrupt)
    return {
        "exists": bool(snapshot.values),
        "awaiting_clarification": bool(interrupts),
        "clarification": clarification,
    }


__all__ = [
    "AgentLLMError",
    "AgentState",
    "LLMProvider",
    "MAX_CRITIC_RETRIES",
    "agent_graph",
    "analyze_gaps",
    "analyze_job_fit",
    "build_agent_graph",
    "call_structured",
    "close_agent_checkpointer",
    "critic_verify",
    "extract_candidate_evidence",
    "get_checkpointer_graph",
    "get_llm_providers",
    "get_thread_snapshot",
    "hitl_clarify",
    "parse_inputs",
    "resume_agent_with_clarification",
    "run_resume_agent",
    "tailor_resume",
    "trace_span",
]
