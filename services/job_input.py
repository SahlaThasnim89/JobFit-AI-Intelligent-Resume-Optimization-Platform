"""Resolve job input from either raw description text or a scraped job URL."""

from __future__ import annotations

from utils import job_scraper


async def resolve_job_description(
    job_description: str | None = None,
    job_url: str | None = None,
) -> str:
    """Return job description text, scraping ``job_url`` when no text is supplied."""
    description = (job_description or "").strip()
    if description:
        return description

    url = (job_url or "").strip()
    if not url:
        raise ValueError("Either job_description or job_url is required")
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("job_url must start with http:// or https://")

    try:
        scraped = await job_scraper.extract_job_from_url(url)
    except Exception as exc:
        raise ValueError(f"Could not scrape job URL: {exc}") from exc

    scraped_description = (scraped.get("description") or "").strip()
    if not scraped_description:
        raise ValueError("Scraped job page did not contain a job description")
    return scraped_description
