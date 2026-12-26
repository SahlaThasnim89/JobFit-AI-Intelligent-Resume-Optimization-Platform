# JobFit-AI

Agentic AI & grounded resume optimization platform.

JobFit-AI turns a job description (raw text or a scraped job URL) and a candidate resume (or the once-stored Master Candidate Profile) into:

1. a strict, structured representation of the job requirements and verified candidate evidence,
2. a deterministic fit analysis (keyword + semantic match scores and real skill gaps),
3. a human-in-the-loop clarification step when must-have skills lack evidence, and
4. a tailored resume summary and bullet points audited by a claim-checking critic so that no skills, metrics, or job titles are fabricated.

The **Master Candidate Profile** can be uploaded/set once (PDF, DOCX, TXT, or manual evidence) and reused for every fit analysis and tailoring run, so callers only need to provide a job description text or job URL. Confirmed HITL answers are merged back into the stored profile by default (`save_to_profile`). The existing job scraping/storage API is preserved for backwards compatibility, and the same agent is exposed to MCP clients (Claude Code, Cursor, ZCode) through `mcp_server.py`.

---

## Architecture

```
                  +------------------------------------------------------+
                  |        Clients: HTTP (/api/v2/*) / MCP clients       |
                  |              ZCode, Cursor, Claude Code              |
                  +------------------+-----------------------+-----------+
                                     |                       |
                    JSON over HTTP   |                       | MCP tools over stdio/HTTP
                                     v                       v
       +---------------------------------------+   +-----------------------------+
       | FastAPI  (main.py)                    |   | mcp_server.py               |
       |   routes/agent_routes.py              |   |   MCPServer (mcp 2.x,       |
       |     POST /api/v2/profile/upload       |   |   FastMCP successor)        |
       |     POST/GET /api/v2/profile          |   |     analyze_job_fit         |
       |     POST /api/v2/tailor/start         |   |     tailor_resume_grounded  |
       |     POST /api/v2/tailor/resume        |   |                             |
       |     POST /api/v2/analyze-fit          |   |                             |
       |                                       |   |                             |
       |   routes/job_route.py  (legacy API)   |   +--------------+--------------+
       |     /analyze-job, /analyze-job-link,  |                  |
       |     /upload-resume, ...               |                  |
       +------------------+--------------------+------------------+
                          |                       |
                          +-----------+-----------+
                                      |
                                      v
   +---------------------------------------------------------------------------------+
   | services/agent_graph.py -- LangGraph StateGraph + checkpointer                  |
   |                            AsyncSqliteSaver on jobfit.db by default             |
   |                            (MemorySaver via AGENT_CHECKPOINT_BACKEND=memory)    |
   |                                                                                 |
   |   START                                                                         |
   |     |                                                                           |
   |     v                                                                           |
   |   parse_inputs  --- LLM extracts strict ParsedJD + CandidateEvidence            |
   |     |                                                                           |
   |     v                                                                           |
   |   analyze_gaps  --- deterministic keyword + semantic scoring (no LLM call)      |
   |     |                                                                           |
   |     +--- critical gaps & not clarified ---> hitl_clarify                       |
   |     |                                          | interrupt()                    |
   |     |                                          | resumes with Command(resume=)  |
   |     |                                          +------> back to analyze_gaps    |
   |     |                                                                           |
   |     +--- no critical gaps / clarified ------> tailor_resume <--------+          |
   |                                                |                     |          |
   |                                                v                     | fail     |
   |                                            critic_verify ------------+ (max 2   |
   |                                                | pass                 retries)  |
   |                                                v                                |
   |                                               END                               |
   +---------------------------------------------------------------------------------+
          |                                |                              |
          v                                v                              v
   LLM providers (fallback order)     Optional tracing             schemas/agent_schemas.py
   1. DeepSeek / Token Router          Langfuse spans, only        strict Pydantic contracts
   2. Groq                             when LANGFUSE_PUBLIC_KEY    (extra="forbid", strict)
   3. generic OpenAI-compatible        is set (no-op otherwise)
          |
          v
   SQLite jobfit.db  (legacy `jobs` table + `candidate_profiles` + LangGraph checkpoints)
```

### Pipeline nodes

| Node | What it does |
|---|---|
| `parse_inputs` | Runs strict JSON LLM extractions: `ParsedJD` from the job description and `CandidateEvidence` from the resume (only facts explicitly present). When a stored `CandidateProfile` supplies the evidence (or `resume_text` is omitted), the pre-parsed `CandidateEvidence` is validated and reused instead of re-parsing the resume. |
| `analyze_gaps` | Deterministic scorer: weighted keyword matching (with skill synonym canonicalization such as `Postgres` -> `postgresql`, `k8s` -> `kubernetes`) plus fuzzy semantic similarity. `match_score = 60% keyword + 40% semantic`; must-have skills weigh 2x nice-to-have. Missing must-have skills become `critical_gaps`. |
| `hitl_clarify` | Calls LangGraph `interrupt()` with the gap questions. The graph pauses (checkpointed in `AsyncSqliteSaver` on `jobfit.db` by default, so it survives restarts). On `Command(resume=answers)` it merges confirmed skills/notes into `CandidateEvidence` and returns to `analyze_gaps` to re-score. |
| `tailor_resume` | Rewrites the summary and 3-6 bullets using ONLY verified candidate evidence. On retries it receives the previous attempt plus `CriticVerdict.feedback`. |
| `critic_verify` | Audits the summary, every bullet, and ATS keywords against `CandidateEvidence`, returning `CriticVerdict`. A failed verdict routes back to `tailor_resume`, bounded to **max 2 retries** (3 tailoring attempts total); otherwise the run ends with `status="max_retries_exceeded"`. |

LLM calls go through an OpenAI-compatible client with provider fallback:
**`DEEPSEEK_*` (DeepSeek direct or Token Router) -> Groq -> generic `LLM_FALLBACK_*`**. Every response is validated against the strict Pydantic schema with one repair attempt per provider before falling back.

---

## Project structure

```
.
|-- main.py                      # FastAPI app (legacy + /api/v2 routers)
|-- run.py                       # Local runner (127.0.0.1:8000)
|-- mcp_server.py                # MCP server (MCPServer / FastMCP)
|-- pyproject.toml, uv.lock      # uv-compatible packaging
|-- Dockerfile, .dockerignore    # Container image
|-- .env.example                 # Environment template
|-- db/session.py                # Async SQLAlchemy engine/session (SQLite)
|-- models/job_model.py          # Legacy Job model (unchanged)
|-- models/candidate_profile_model.py  # CandidateProfile SQLite table
|-- routes/
|   |-- job_route.py             # Legacy endpoints (unchanged)
|   `-- agent_routes.py          # /api/v2 agent + profile endpoints
|-- schemas/
|   |-- job_schema.py            # Legacy schemas (unchanged)
|   |-- agent_schemas.py         # Strict agent contracts
|   `-- agent_api.py             # /api/v2 request models
|-- services/
|   |-- job_service.py           # Legacy job persistence
|   |-- agent_graph.py           # LLM client, scorer, StateGraph, helpers
|   |-- profile_service.py       # Master Candidate Profile persistence/merge
|   `-- job_input.py             # job_description / job_url resolution
|-- utils/
|   |-- extractDataWithAI.py     # Legacy Groq JD extraction
|   |-- job_scraper.py           # Playwright LinkedIn scraper
|   `-- resume_extractor.py      # PDF/DOCX/TXT text extraction
`-- tests/
    |-- conftest.py              # Offline env + isolated temp SQLite DB per test
    |-- golden/                  # Golden-set fixtures (clean, retry, HITL)
    |-- test_agent_graph.py
    |-- test_checkpointer.py      # SQLite HITL persistence across restarts
    |-- test_profile_api.py       # Profile upload/POST/GET, URL input, save_to_profile
    |-- test_profile_and_url.py   # Profile-once flows: JD-only / mocked URL fit + HITL
    `-- test_v2_api_and_mcp.py
```

---

## Quick start (uv)

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/). Playwright's Chromium is needed for job URL scraping (the legacy `/analyze-job-link` endpoint and `job_url` on `/api/v2/analyze-fit` and `/api/v2/tailor/start`).

```bash
uv sync
uv run playwright install chromium

cp .env.example .env
# Edit .env and set at least DEEPSEEK_API_KEY

uv run python run.py
# or: uv run uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

- API docs (Swagger): http://127.0.0.1:8000/docs
- Health/root: `GET /` -> `{"Hello": "World"}`

Run the offline test suite (mocked LLM, no API keys or network needed):

```bash
uv run pytest -q
```

Lint the new agent code:

```bash
uv run ruff check main.py mcp_server.py routes/agent_routes.py \
  schemas/agent_schemas.py schemas/agent_api.py services/agent_graph.py tests
```

> The legacy modules (`routes/job_route.py`, `utils/`, `models/`, `db/`, `services/job_service.py`) are intentionally left unchanged to preserve existing database models and API behavior, so a repo-wide `ruff check .` still reports pre-existing style findings there.

---

## Environment variables

Copy `.env.example` to `.env`. `.env` is git-ignored.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `DEEPSEEK_API_KEY` | Yes (for agent endpoints) | - | Primary OpenAI-compatible provider key (DeepSeek direct or Token Router). |
| `DEEPSEEK_BASE_URL` | No | `https://api.deepseek.com` | Set to `https://api.tokenrouter.com/v1` when using Token Router. |
| `DEEPSEEK_MODEL` | No | `deepseek-chat` | Model id; e.g. Token Router may use `deepseek/deepseek-v4.1-flash-1214-free`. |
| `GROQ_API_KEY` | No | - | Fallback provider #1 (skipped if unset). |
| `GROQ_BASE_URL` | No | `https://api.groq.com/openai/v1` | Groq OpenAI-compatible endpoint. |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` | Groq model. |
| `LLM_FALLBACK_API_KEY` | No | - | Fallback provider #2 (any OpenAI-compatible API). |
| `LLM_FALLBACK_BASE_URL` | No | `https://api.openai.com/v1` | Fallback base URL. |
| `LLM_FALLBACK_MODEL` | No | `gpt-4o-mini` | Fallback model. |
| `AGENT_CHECKPOINT_BACKEND` | No | `sqlite` | Checkpointer backend: `sqlite` persists HITL threads in `jobfit.db` across restarts; `memory` uses ephemeral in-process `MemorySaver`. |
| `AGENT_CHECKPOINT_DB_PATH` | No | `jobfit.db` | SQLite file for LangGraph checkpoints (defaults to the existing app database). |
| `LANGFUSE_PUBLIC_KEY` | No | - | Enables Langfuse tracing when set (no-op otherwise). |
| `LANGFUSE_SECRET_KEY` | No | - | Langfuse secret key. |
| `LANGFUSE_HOST` | No | Langfuse default | Langfuse host, e.g. `https://cloud.langfuse.com`. |

Providers are tried in order: DeepSeek -> Groq -> generic fallback. If no provider is configured, agent endpoints return **503** with an actionable message.

---

## API reference

### Legacy endpoints (preserved, unchanged)

| Method & path | Description |
|---|---|
| `GET /` | Hello world health response. |
| `POST /analyze-job` | Body `{company, job_title, job_description}`; legacy Groq extraction + saves a `Job` row. |
| `POST /analyze-job-link?url=...` | Playwright scrape of a job URL (LinkedIn-style selectors) + extraction + save. |
| `POST /upload-resume` | Multipart upload placeholder (returns filename); preserved as-is. |
| `GET /items/{item_id}` | Existing placeholder route. |
| `POST /compute-match` | Existing placeholder route. |

### Agent API (`/api/v2`)

Common error responses:
- **422** - request validation failed (e.g. both or neither of `job_description`/`job_url`, missing `clarification`, unsupported/empty resume file, invalid manual evidence, no `resume_text` and no stored Master Candidate Profile, or `job_url` scraping failed / returned empty / login-walled content).
- **404** - `thread_id` not found (resume endpoint) or profile not created yet (`GET /api/v2/profile`).
- **409** - thread exists but is not awaiting clarification.
- **503** - LLM provider missing/unavailable (`AgentLLMError`).
- **500** - unexpected agent failure.

#### Master Candidate Profile endpoints

The profile is stored in the `candidate_profiles` SQLite table (`profile_id="default"`) with `raw_resume_text`, `evidence_json` (`CandidateEvidence`), and `updated_at`.

##### `POST /api/v2/profile/upload`

Multipart upload (`file` field) accepting `.pdf`, `.docx`, or `.txt` resumes (max 10 MB). The server extracts text (`pypdf` for PDF, `python-docx` for DOCX, UTF-8/latin-1 for TXT), parses it into `CandidateEvidence` with the same evidence-extraction prompt used by `parse_inputs`, and saves it as the Master Candidate Profile.

```bash
curl -X POST http://127.0.0.1:8000/api/v2/profile/upload -F "file=@resume.pdf"
```

Response:
```json
{
  "profile_id": "default",
  "raw_resume_text": "Jane Doe ...",
  "evidence": {
    "verified_skills": ["Python", "PostgreSQL"],
    "roles": ["Backend Engineer at Acme (2021-2024)"],
    "metrics": ["Reduced latency by 40%"],
    "projects": []
  },
  "evidence_json": { "...": "same CandidateEvidence object" },
  "updated_at": "2026-12-26T12:34:56+00:00"
}
```

##### `POST /api/v2/profile`

Create or update the profile from `resume_text` and/or manual `CandidateEvidence` fields (`verified_skills`, `roles`, `metrics`, `projects`). At least one field is required.

```json
{
  "resume_text": "Backend Engineer at Acme (2021-2024). Built Python APIs with PostgreSQL...",
  "verified_skills": ["Kubernetes"],
  "projects": ["Portfolio API"]
}
```

Merge semantics:
- `resume_text` provided: it is parsed into evidence via LLM, `raw_resume_text` is replaced, the parsed evidence becomes the base, and any manual fields are merged on top (deduped).
- Manual fields only: they are merged into the existing stored evidence (or an empty base for a brand-new manual profile) and the existing `raw_resume_text` is preserved. No LLM call is made.
- Omit `resume_text` entirely if the profile was created manually — the stored `evidence_json` is then reused directly by `/analyze-fit` and `/tailor/start` without re-parsing.

##### `GET /api/v2/profile`

Returns the stored profile (same shape as above) or **404** if it has not been created yet.

#### `POST /api/v2/analyze-fit`

Analyzes resume/JD fit with deterministic scoring only (no resume generation). Provide **exactly one** of `job_description` text or `job_url` (sending both or neither returns **422**). `job_url` is fetched with a fast async `httpx` request — JSON-LD `JobPosting` data is preferred, otherwise readable HTML text is extracted with BeautifulSoup — and falls back to the Playwright scraper in `utils/job_scraper.py` when the fast path fails. Scraping failures, empty pages, and login-walled/anti-bot pages return a clear **422**. `resume_text` is optional — when omitted, the stored Master Candidate Profile evidence is used directly (no resume LLM re-parse). Returns **422** if neither a job source nor a resume/profile source is available.

Request:
```json
{
  "job_description": "Backend Engineer (Remote). Must have Python, PostgreSQL, Kubernetes. Nice: AWS.",
  "resume_text": "Backend Engineer at Acme (2021-2024). Built Python APIs with PostgreSQL, cut latency 40%. Docker."
}
```
Or, using the stored profile and a job URL:
```json
{
  "job_url": "https://www.linkedin.com/jobs/view/..."
}
```

Response (example):
```json
{
  "status": "completed",
  "parsed_jd": {
    "role_title": "Backend Engineer",
    "must_have_skills": ["Python", "PostgreSQL", "Kubernetes"],
    "nice_to_have_skills": ["AWS"],
    "experience_years": null,
    "location_constraints": ["Remote"]
  },
  "candidate_evidence": {
    "verified_skills": ["Python", "PostgreSQL", "Docker"],
    "roles": ["Backend Engineer at Acme (2021-2024)"],
    "metrics": ["Cut latency by 40%"],
    "projects": []
  },
  "gap_analysis": {
    "match_score": 64,
    "matched_items": ["Python", "PostgreSQL"],
    "missing_items": ["Kubernetes", "AWS"],
    "clarifying_questions": ["Your resume shows no evidence of 'Kubernetes', ..."]
  },
  "match_score": 64,
  "keyword_score": 57.14,
  "semantic_score": 73.57,
  "critical_gaps": ["Kubernetes"]
}
```

#### `POST /api/v2/tailor/start`

Runs the full graph until it either completes or pauses at the HITL interrupt. Provide **exactly one** of `job_description` text or `job_url` (both or neither returns 422; `job_url` uses the same fast httpx extraction with Playwright fallback). `resume_text` is optional; when omitted, the stored Master Candidate Profile evidence is used.

Request:
```json
{
  "job_description": "Senior Backend Engineer (Remote). Must have Python and Kubernetes.",
  "resume_text": "Senior Backend Engineer at Acme (2021-2024). Built Python services; reduced latency by 40%.",
  "thread_id": "optional-custom-thread-id"
}
```
Or with the stored profile and a job URL:
```json
{
  "job_url": "https://www.linkedin.com/jobs/view/..."
}
```
`thread_id` is optional; one is generated if omitted.

If critical gaps exist, the response is `200` with:
```json
{
  "thread_id": "8b0c62f0c0d84c1a9f27e9a5d1a2f3b4",
  "status": "awaiting_clarification",
  "awaiting_clarification": true,
  "clarification": {
    "type": "clarification_required",
    "message": "Some must-have requirements are not evidenced in the resume. Confirm any unlisted experience or skip to continue.",
    "critical_gaps": ["Kubernetes"],
    "questions": ["Your resume shows no evidence of 'Kubernetes', which the job lists as required. ..."],
    "match_score": 64,
    "how_to_respond": "Resume with a string, a list of confirmed skills, or an object such as {'confirmed_skills': [...], 'answers': {skill: answer}}."
  },
  "clarified": false,
  "parsed_jd": { "...": "..." },
  "candidate_evidence": { "...": "..." },
  "gap_analysis": { "...": "..." },
  "keyword_score": 42.86,
  "semantic_score": 68.57,
  "critical_gaps": ["Kubernetes"],
  "tailored_resume": null,
  "critic_verdict": null,
  "retry_count": 0
}
```

If there are no critical gaps (or all are covered), the run goes through `tailor_resume` and `critic_verify` in the same request and returns `status: "completed"` with `tailored_resume`:
```json
{
  "summary": "...",
  "tailored_bullets": ["..."],
  "ats_keywords_added": ["Python", "PostgreSQL"]
}
```
and `critic_verdict`:
```json
{
  "passed": true,
  "fabricated_claims": [],
  "feedback": "All claims are grounded in the verified evidence."
}
```

#### `POST /api/v2/tailor/resume`

Resumes an interrupted thread with the user's answers. `clarification` also accepts the alias `answers`.

Request:
```json
{
  "thread_id": "8b0c62f0c0d84c1a9f27e9a5d1a2f3b4",
  "clarification": {
    "confirmed_skills": ["Kubernetes"],
    "notes": ["Managed Kubernetes clusters at Acme for 2 years, cutting deploy time by 30%"]
  },
  "save_to_profile": true
}
```
`save_to_profile` defaults to `true`: after resuming, the confirmed evidence (verified skills and candidate-confirmation notes) is merged back into the existing stored Master Candidate Profile. Set it to `false` to skip the profile update. If no profile exists, the flag is a no-op.

Accepted clarification formats (string, list, or object):
- Free text: `"I used Kubernetes at Acme for 2 years"` - adds any critical-gap skills named in the text plus a candidate-confirmation note. `"skip"` skips without adding evidence.
- List of confirmed skills: `["Kubernetes"]`.
- Object: `{"confirmed_skills": [...], "answers": {"Kubernetes": "yes, at Acme"}, "notes": ["..."]}`.

The response has the same shape as `/tailor/start`, with `status`:
- `"completed"` - critic passed (`retry_count` is 0, 1, or 2);
- `"max_retries_exceeded"` - critic still rejected after 2 retries; inspect `critic_verdict.feedback` and `tailored_resume`.

**Thread state (HITL persistence):** by default the graph is compiled with `AsyncSqliteSaver` using the existing `jobfit.db` (checkpoints are stored in the `checkpoints`/`writes` tables alongside the legacy `jobs` table and `candidate_profiles`). Interrupted `/tailor/start` threads and their clarification state **survive server restarts** and can be resumed later with the same `thread_id`. Keep a single uvicorn worker when using SQLite; for multi-worker or horizontally scaled deployments use a shared Postgres/Redis LangGraph checkpointer. Set `AGENT_CHECKPOINT_BACKEND=memory` for ephemeral in-process `MemorySaver` (the offline test suite does this).

---

## Agent data contracts

All models in `schemas/agent_schemas.py` use `extra="forbid"`, strict types, whitespace stripping, and blank-item rejection/order-preserving case-insensitive dedupe for string lists.

| Model | Fields |
|---|---|
| `ParsedJD` | `role_title`, `must_have_skills`, `nice_to_have_skills`, `experience_years`, `location_constraints` |
| `CandidateEvidence` | `verified_skills`, `roles`, `metrics`, `projects` |
| `GapAnalysis` | `match_score` (0-100), `matched_items`, `missing_items`, `clarifying_questions` |
| `TailoredResumeOutput` | `summary`, `tailored_bullets`, `ats_keywords_added` |
| `CriticVerdict` | `passed`, `fabricated_claims`, `feedback` (rejects `passed=true` with fabrications, and rejects `passed=false` with blank feedback) |

SQLite storage in `jobfit.db`:
- `jobs` — legacy job rows (`models/job_model.py`).
- `candidate_profiles` — Master Candidate Profile: `profile_id` (primary key, default `"default"`), `raw_resume_text`, `evidence_json` (`CandidateEvidence` JSON), `updated_at` (`models/candidate_profile_model.py`).
- `checkpoints` / `writes` — LangGraph `AsyncSqliteSaver` HITL thread state.

---

## Offline golden-set tests

The suite is strictly offline: `tests/conftest.py` clears all provider/tracing env vars before each test, gives every test an isolated temporary SQLite DB (never touching your `jobfit.db`), and tests inject mocked LLM outputs through `services.agent_graph.call_structured`.

```bash
uv run pytest -q
```

Golden cases in `tests/golden/`:

| Fixture | Scenario |
|---|---|
| `clean_pass.json` | All requirements evidenced; first tailored output is grounded; critic passes; score 100. |
| `hallucination_retry.json` | Tailored output invents `AWS` and `Terraform`; critic rejects with fabricated claims and feedback; retry gets the feedback and produces grounded output; `retry_count == 1`. |
| `hitl_interrupt_resume.json` | Resume lacks must-have `Kubernetes`; graph pauses at `interrupt()` with a clarifying question; resume merges confirmed experience, re-scores, then completes. |

`tests/test_agent_graph.py` also covers bounded critic retries (max 2), skip-clarification flow, deterministic synonym/semantic scoring, provider fallback order, missing-key 503 behavior, Langfuse no-op, and JSON fence parsing. `tests/test_v2_api_and_mcp.py` covers all `/api/v2` routes, status/error mappings, and MCP tool registration/dispatch. `tests/test_checkpointer.py` verifies that HITL threads in `AsyncSqliteSaver` survive a simulated server restart and can be resumed from the persisted SQLite file. `tests/test_profile_api.py` covers manual and resume-based profile creation/merging, real PDF/DOCX/TXT upload extraction, job URL ingestion (fast httpx path, JSON-LD preference, login-wall-to-Playwright fallback, clear 422 on failed/empty/login-walled pages, mutually exclusive `job_description`/`job_url` validation), profile-only fit analysis, `save_to_profile` merging (and opt-out), and input validation errors. `tests/test_profile_and_url.py` covers the save-once flows end to end: analyze-fit and tailor-start with only `job_description` or a mocked `job_url` (stored profile evidence reused without re-parsing) and HITL answers persisted back to the profile.

---

## MCP server

`mcp_server.py` exposes JobFit-AI as MCP tools for Claude Code, Cursor, ZCode, or any MCP client.

Run directly:
```bash
uv run python mcp_server.py            # stdio transport (default)
# optional: MCP_TRANSPORT=sse or MCP_TRANSPORT=streamable-http
```

Tools:
| Tool | Parameters | Description |
|---|---|---|
| `analyze_job_fit` | `job_description`, `resume_text`, `job_url` | Deterministic fit analysis (same as `/api/v2/analyze-fit`). Provide exactly one of description text or URL (URL uses httpx extraction with Playwright fallback); omit `resume_text` to use the stored Master Candidate Profile. Returns match scores, matched/missing items, critical gaps, questions. |
| `tailor_resume_grounded` | `job_description`, `resume_text`, `thread_id`, `clarification`, `confirmed_skills`, `job_url`, `save_to_profile` | Starts a grounded tailoring run (exactly one of text or URL; omit `resume_text` to use the stored profile). If it returns `status: "awaiting_clarification"`, ask the user the returned questions, then call again with the same `thread_id` plus `clarification` (free text or `"skip"`) and/or `confirmed_skills`; confirmed evidence is merged back into the profile unless `save_to_profile=False`. |

Client configuration:

**ZCode** - workspace `.zcode/config.json` (auto-connects on session start; `.zcode/` is git-ignored):
```json
{
  "mcp": {
    "servers": {
      "jobfit-ai": {
        "command": "uv",
        "args": [
          "run",
          "--directory",
          "C:/Users/sahla/projects/JobFit-AI-Intelligent-Resume-Optimization-Platform",
          "python",
          "mcp_server.py"
        ]
      }
    }
  }
}
```

**Cursor** - `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global):
```json
{
  "mcpServers": {
    "jobfit-ai": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "C:/Users/sahla/projects/JobFit-AI-Intelligent-Resume-Optimization-Platform",
        "python",
        "mcp_server.py"
      ]
    }
  }
}
```

**Claude Code**:
```bash
claude mcp add jobfit-ai -- uv run --directory "C:/Users/sahla/projects/JobFit-AI-Intelligent-Resume-Optimization-Platform" python mcp_server.py
```
or add the same `mcpServers` object to `.mcp.json` in the repository root and check with `/mcp`.

Notes:
- Use the absolute path to `uv` (e.g. `C:/Users/sahla/AppData/Local/hermes/bin/uv.exe`) if the client cannot find `uv` on `PATH`.
- The server loads the project's `.env` automatically because `--directory` changes its working directory to the repository.

---

## Docker

The image uses `python:3.12-slim`, installs dependencies via `uv` from `uv.lock`, installs Playwright Chromium + OS libraries, runs as non-root `appuser`, and includes a `HEALTHCHECK` against `GET /`.

```bash
docker build -t jobfit-ai .
docker run --rm -p 8000:8000 --env-file .env jobfit-ai
```

Optional SQLite persistence (database defaults to `/app/jobfit.db`; this persists the legacy `jobs` table, the Master Candidate Profile, and HITL checkpoint threads across restarts):
```bash
docker run --rm -p 8000:8000 --env-file .env \
  -v "$(pwd)/jobfit.db:/app/jobfit.db" jobfit-ai
```

Run the MCP server inside the image over stdio:
```bash
docker run --rm -i --env-file .env jobfit-ai python mcp_server.py
```

---

## Notes and limitations

- **Legacy compatibility:** existing `Job` model, `jobfit.db`, and `routes/job_route.py` endpoints are untouched. `jobfit.db` is ignored by git and created at runtime (or reused if present); the new `candidate_profiles` table is created alongside `jobs` via `Base.metadata.create_all` (and lazily by the MCP process on first profile access).
- **Master Candidate Profile:** one profile (`profile_id="default"`) stores `raw_resume_text`, `evidence_json`, and `updated_at`. Uploads accept `.pdf`, `.docx`, and `.txt` (max 10 MB). Manual-only updates merge additively; a `resume_text` submission rebuilds the base evidence from the parsed resume and merges manual fields on top. Fit/tailor requests reuse the stored structured evidence directly instead of re-parsing the resume.
- **Job URL ingestion:** `job_input.resolve_job_description()` requires exactly one of `job_description` or `job_url`. URLs use a fast async `httpx` fetch with JSON-LD `JobPosting` / BeautifulSoup text extraction, then fall back to the Playwright scraper; empty, login-walled, blocked, or too-short pages fail with a clear 422 `JobScrapeError`.
- **HITL state:** persisted across restarts in `jobfit.db` via `AsyncSqliteSaver` by default; set `AGENT_CHECKPOINT_BACKEND=memory` for ephemeral in-process state or point `AGENT_CHECKPOINT_DB_PATH` at another SQLite file. See the thread-state note above.
- **Deterministic scoring:** semantic similarity uses canonicalized tokens, synonym mapping, and fuzzy sequence matching - no embedding model or external call.
- **Tracing:** Langfuse spans are created for every node and LLM call only when `LANGFUSE_PUBLIC_KEY` is configured; otherwise tracing is a silent no-op.
- **Critic retries:** bounded to 2 retries after the first tailoring attempt; the loop never exceeds 3 tailoring calls.
