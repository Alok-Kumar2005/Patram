# Patram RAG — Track 2: "Read, then retrieve"

Patram Innovision Hackathon by BharatGen — multi-document QA system with page citations powered by Patram 1.5 output.

See [AGENTS.md](AGENTS.md) for all project rules, architecture, and hard requirements.

## Quickstart

```powershell
Copy-Item .env.example .env
uv sync --extra dev
uv run uvicorn backend.app.main:app --reload
```

- Health check: `GET http://localhost:8000/health`
- Tests: `uv run pytest`
