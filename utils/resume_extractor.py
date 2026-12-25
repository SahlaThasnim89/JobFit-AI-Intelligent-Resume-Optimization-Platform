"""Extract plain text from uploaded PDF, DOCX, and TXT resume files."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _extract_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
    except Exception as exc:
        raise ValueError("Could not read PDF resume") from exc
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            # Skip unreadable pages; fail below only if no page yields text.
            continue
    return "\n".join(pages)


def _extract_docx(content: bytes) -> str:
    try:
        document = Document(BytesIO(content))
    except Exception as exc:
        raise ValueError("Could not read DOCX resume") from exc
    lines = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text and cell.text.strip()
            ]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _extract_txt(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode TXT resume")


def extract_resume_text(filename: str | None, content: bytes) -> str:
    """Extract text from a .pdf, .docx, or .txt upload; raise ValueError when invalid."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported resume file type '{suffix or filename or 'unknown'}'. "
            "Use .pdf, .docx, or .txt."
        )
    if not content:
        raise ValueError("Uploaded resume file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Resume file is too large (max 10 MB)")

    if suffix == ".pdf":
        text = _extract_pdf(content)
    elif suffix == ".docx":
        text = _extract_docx(content)
    else:
        text = _extract_txt(content)

    text = text.strip()
    if not text:
        raise ValueError("No readable text found in the uploaded resume")
    return text


async def extract_resume_text_async(filename: str | None, content: bytes) -> str:
    return await asyncio.to_thread(extract_resume_text, filename, content)
