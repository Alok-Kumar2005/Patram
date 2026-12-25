# AGENTS.md — Project Rules & Architecture Guide

> **Read this file at the start of every session before planning or editing code.**

## Project Overview

- **Hackathon:** Patram Innovision Hackathon by BharatGen — **Track 2: "Read, then retrieve"**
- **Core question:** *What is the best way to turn Patram 1.5 output into a system that finds and answers questions across many documents?*

## Hard Requirements

1. **Public repository** that builds the system and answers questions with **page citations**.
2. **Patram 1.5 does ALL document reading** in the submitted product and final results, via BharatGen's API.
   - Until BharatGen API access arrives, Gemini stands in as a **dev-only** reader controlled by the `READER` env var (`patram` | `gemini` | `modal`).
   - **Answering LLMs only see the reader's text output** — never raw PDF bytes or page images.
3. **Say `"not found"`** when the answer is absent from the retrieved document text. Do not hallucinate or extrapolate unsupported answers.
4. **Broad document & language support:**
   - Many documents (multi-document corpus)
   - Long PDFs
   - Tables and charts (represented via the reader's text output)
   - Indian-language questions over English documents
5. **Reproducible evaluation:**
   - Evaluate on public benchmarks.
   - Compare with at least one other document-reading approach.
   - A single script reproduces all results. **Non-reproducible results score zero.**
6. **Data safety & integrity:**
   - Use **only public, synthetic, or permitted documents**.
   - **Never** commit or process real Aadhaar, PAN, bank, or medical records.
   - **Never** train or tune on benchmark test data.

## Technology Stack

- **Runtime & Packaging:** Python `3.11`, `uv` (with `uv.lock` committed)
- **Backend:** FastAPI (async)
- **Agent & Orchestration:** LangChain v1, LangGraph v1
  - **MUST use `langchain.agents.create_agent`.**
  - **DO NOT use `create_react_agent`.**
- **Vector Database:** Pinecone (`langchain-pinecone`, `AsyncPinecone`)
- **Relational DB / Checkpointing:** Neon Postgres (`async psycopg`, `AsyncPostgresSaver`)
- **Authentication & Tenant Isolation:**
  - **Authentication is required** on user-facing routes.
  - One user has many chats; **each chat has its own Pinecone namespace/index, created only when a PDF is uploaded.**
  - **Users can never access another user's data** (enforce user ownership on every DB query, checkpoint `thread_id`, and Pinecone namespace/index lookup).
- **Model Gateway:** LiteLLM (SDK and Router, via `langchain-litellm`)
  - **ALL** LLM, vision, and embedding calls **MUST** go through LiteLLM.
  - **SECURITY:** Pin a known-safe `litellm` version. **NEVER** use `1.82.7` or `1.82.8` (compromised PyPI supply-chain release on 2026-03-24).
  - Model names **MUST** come from environment variables:
    - `PRIMARY_LLM`
    - `FALLBACK_LLMS`
    - `JUDGE_LLM`
    - `VISION_LLM`
    - `EMBED_MODEL`
  - Providers: Groq and Gemini free tiers (verify currently free models with tool calling from official model lists; do not hard-code names from memory).
- **Backup Reader:** Modal (`modal_app/`) — backup reader only.
- **Evaluation:** DeepEval
- **Tracing:** LangSmith tracing via **env vars only** (the repo owner handles tracing).
- **Frontend:** Next.js + TypeScript (`frontend/`)

## Async & Code Standards

- **All I/O must be async:**
  - `async def` endpoints, services, and DB/vector/agent helpers
  - `AsyncPinecone` (via `pinecone` / `langchain-pinecone`)
  - `AsyncPostgresSaver`
  - async `psycopg` (`psycopg.AsyncConnection` / `psycopg_pool.AsyncConnectionPool`)
  - `httpx.AsyncClient`
  - `ainvoke` / `astream` for LangChain / LangGraph calls
  - Wrap unavoidable blocking calls in `asyncio.to_thread(...)`.
- **Check current official docs** before using any library API.
- **Pin versions** in `pyproject.toml` and maintain `uv.lock`.
- **Structured logging** via `backend/app/core/logging.py`. Never use bare `print()` in application code.
- **Configuration** via `pydantic-settings` in `backend/app/core/settings.py`.

## Repository Layout

```text
backend/
  app/
    api/          # FastAPI routers (e.g. /health, future ingestion & QA routes)
    agent/        # LangChain v1 create_agent & LangGraph v1 workflows
    ingestion/    # Document reader adapters (Patram 1.5, dev Gemini, Modal backup) & chunking
    retrieval/    # Pinecone indexing (langchain-pinecone), hybrid/semantic retrieval, citations
    db/           # Neon Postgres async connection pool & AsyncPostgresSaver setup
    core/         # Settings (pydantic-settings), structured logging, shared helpers
modal_app/        # Backup reader Modal app
eval/
  datasets/       # Public benchmark dataset configs / download scripts (no private PDFs)
  golden/         # Golden Q&A evaluation sets
  results/        # Reproducible eval outputs
  cache/          # Cached reader/eval artifacts (gitignored where large)
frontend/         # Next.js + TypeScript UI
tests/            # Pytest async test suite
scripts/          # One-command reproduction, ingestion, and utility scripts
docs/             # Architecture notes, benchmark reports, API docs
```

## Verification Checklist

- `uv sync` succeeds cleanly on Python 3.11.
- `GET /health` returns HTTP `200` with service status metadata.
- `uv run pytest` passes.

