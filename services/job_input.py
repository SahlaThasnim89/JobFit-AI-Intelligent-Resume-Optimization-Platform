"""Resolve job input from description text or a scraped job URL.

Job URLs are fetched with a fast ``httpx`` request first (JSON-LD JobPosting data is
preferred, otherwise readable HTML text is extracted with BeautifulSoup). If that
fails or returns empty/login-walled content, the Playwright scraper in
``utils/job_scraper.py`` is used as a fallback.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from typing import Any

import httpx
from bs4 import BeautifulSoup

from utils import job_scraper

logger = logging.getLogger(__name__)

HTTP_TIMEOUT_SECONDS = 15.0
MIN_JOB_TEXT_CHARS = 80
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

_LOGIN_WALL_MARKERS = (
    "sign in to continue",
    "sign in to view",
    "sign in to access",
    "log in to continue",
    "login to continue",
    "please log in",
    "please sign in",
    "join now to view",
    "join linkedin",
    "authwall",
    "enable javascript",
    "javascript is disabled",
    "verify you are human",
    "are you a robot",
    "captcha",
    "access denied",
    "you must be logged in",
    "create an account to continue",
    "page not found",
    "job no longer available",
    "this job is no longer",
    "no longer accepting applications",
)


class JobScrapeError(ValueError):
    """Raised when a job URL cannot be turned into usable job description text."""


def _iter_jsonld_nodes(data: Any) -> Iterator[dict[str, Any]]:
    if isinstance(data, list):
        for item in data:
            yield from _iter_jsonld_nodes(item)
    elif isinstance(data, dict):
        yield data
        graph = data.get("@graph")
        if isinstance(graph, list):
            for item in graph:
                yield from _iter_jsonld_nodes(item)


def _html_to_text(html: str) -> str:
    if not html or not html.strip():
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template", "svg", "iframe"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _extract_jsonld_job_description(soup: BeautifulSoup) -> str:
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string if script.string is not None else script.get_text()
        if not raw or not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        for node in _iter_jsonld_nodes(data):
            type_value = node.get("@type")
            types = type_value if isinstance(type_value, list) else [type_value]
            if "JobPosting" not in types:
                continue
            description = node.get("description")
            if isinstance(description, str) and description.strip():
                text = _html_to_text(description)
                if text:
                    return text
    return ""


def extract_text_from_html(html: str) -> str:
    """Extract readable job text from HTML, preferring JSON-LD JobPosting data."""
    if not html or not html.strip():
        return ""
    soup = BeautifulSoup(html, "html.parser")
    jsonld = _extract_jsonld_job_description(soup)
    if jsonld:
        return jsonld

    for tag in soup(
        ["script", "style", "noscript", "template", "svg", "header", "footer", "nav", "iframe"]
    ):
        tag.decompose()
    container = soup.find("main") or soup.find("article") or soup.body or soup
    text = container.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _validate_job_text(text: str, source: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError(f"Job page from {source} returned empty content")
    lowered = cleaned.casefold()
    for marker in _LOGIN_WALL_MARKERS:
        if marker in lowered:
            raise ValueError(
                f"Job page from {source} appears login-walled or blocked "
                f"(matched '{marker}')"
            )
    if len(cleaned) < MIN_JOB_TEXT_CHARS:
        raise ValueError(
            f"Job page from {source} returned too little readable text "
            f"({len(cleaned)} characters)"
        )
    return cleaned


def _describe_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.HTTPError):
        return f"{type(exc).__name__}: {exc}"
    return str(exc) or type(exc).__name__


async def _httpx_get_text(url: str) -> str:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=HTTP_TIMEOUT_SECONDS,
        headers=headers,
    ) as client:
        response = await client.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if content_type and not any(
            allowed in content_type
            for allowed in ("text/html", "application/xhtml", "text/plain")
        ):
            raise ValueError(f"Unsupported content type '{content_type}'")
        return response.text


async def fetch_job_description_from_url(url: str) -> str:
    """Fetch JD text from a URL: fast httpx extraction, then Playwright fallback."""
    url = (url or "").strip()
    if not url:
        raise ValueError("job_url is required")
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("job_url must start with http:// or https://")

    fast_error: str
    try:
        html = await _httpx_get_text(url)
        text = _validate_job_text(extract_text_from_html(html), "HTTP fetch")
        return text
    except Exception as exc:
        fast_error = _describe_error(exc)
        logger.info(
            "Fast HTTP job fetch failed for %s (%s); trying Playwright fallback",
            url,
            fast_error,
        )

    try:
        scraped = await job_scraper.extract_job_from_url(url)
        description = scraped.get("description") if isinstance(scraped, dict) else None
        return _validate_job_text(description or "", "Playwright scraper")
    except Exception as exc:
        slow_error = _describe_error(exc)
        logger.warning("Playwright job scrape failed for %s (%s)", url, slow_error)
        raise JobScrapeError(
            "Could not extract a usable job description from job_url. "
            f"Fast HTTP fetch failed: {fast_error}. "
            f"Playwright fallback failed: {slow_error}."
        ) from exc


async def resolve_job_description(
    job_description: str | None = None,
    job_url: str | None = None,
) -> str:
    """Return JD text from exactly one of ``job_description`` or ``job_url``."""
    description = (job_description or "").strip()
    url = (job_url or "").strip()
    if description and url:
        raise ValueError("Provide either job_description or job_url, not both")
    if description:
        return description
    if not url:
        raise ValueError("Either job_description or job_url is required")
    return await fetch_job_description_from_url(url)
