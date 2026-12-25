# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

# Install uv from the official image for fast, reproducible dependency installs
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# 1) Install Python dependencies first so Docker layer caching survives code edits
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) Install Chromium + OS libraries required by Playwright's headless scraper
RUN uv run --frozen --no-dev playwright install --with-deps chromium \
    && chmod -R a+rX /ms-playwright \
    && rm -rf /var/lib/apt/lists/*

# 3) Copy application code (preserves existing module layout)
COPY main.py run.py mcp_server.py ./
COPY db ./db
COPY models ./models
COPY routes ./routes
COPY schemas ./schemas
COPY services ./services
COPY utils ./utils

# 4) Run as an unprivileged user; /app stays writable for the SQLite database
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=3)"]

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
