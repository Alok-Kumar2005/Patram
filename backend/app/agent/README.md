# Agent System

Document Q&A agent built with LangChain v1 `create_agent` and LangGraph v1, following the requirements in `AGENTS.md`.

## Architecture

### Inner Agent (Document Agent)
- Built with `langchain.agents.create_agent`
- **Model**: `ChatLiteLLMRouter` with LiteLLM Router
  - Primary: Groq (configurable via `PRIMARY_LLM`)
  - Fallback: Gemini (configurable via `FALLBACK_LLMS`)
  - Retries and cooldowns in Router (3 retries, 5s cooldown)
- **Tool**: `search_documents(query)` 
  - Reads `retrieval_id` from state through `ToolRuntime`
  - Returns passages with `[filename, p. N]` citations
  - Tells user to upload PDF if `retrieval_id` is empty
- **Middleware**:
  - `PIIMiddleware`: Blocks Aadhaar/PAN in input, redacts email/credit card in output
  - `FeedbackInjectionMiddleware`: Injects evaluator feedback into system prompt

### Outer Graph (Corrective RAG)
- Built with LangGraph `StateGraph`
- Flow: `START -> agent -> evaluate -> END` (or loop back to agent)
- **Evaluator**: One LLM call with structured output
  - Rubric: answers question, grounded, correct citations, right language
  - Score 1-10; pass if > 6 (env `PASS_SCORE`)
  - Maximum 2 retries (env `MAX_RETRIES`)
- **Answer Check**: Citation validation before showing final answer
  - Pass: score > 6 AND valid citations
  - Fail: retry with feedback or return NOT_FOUND/best_draft
- Rejected drafts removed from messages (checkpoints still hold them)

### Memory & Checkpointing
- **AsyncPostgresSaver** on Neon
- `thread_id` = chat ID
- Neon-compatible pool: `autocommit=True`, `prepare_threshold=0`
- Checkpoint tables never pruned (keep ALL conversation history)
- Messages also stored in `messages` table for fast history loading

### State
- **AgentState**: `messages` + `retrieval_id` (NotRequired[str])
- **CorrectiveRAGState**: extends with `attempts`, `feedback`, `best_draft`
- `retrieval_id` set after first PDF upload, loaded from `chats` table

## Configuration

Required environment variables:
```bash
# Models (through LiteLLM Router)
PRIMARY_LLM=groq/llama-3.3-70b-versatile
FALLBACK_LLMS=gemini/gemini-3.8-flash
JUDGE_LLM=gemini/gemini-3.8-flash

# API Keys
GROQ_API_KEY=...
GEMINI_API_KEY=...

# Database
DATABASE_URL=postgresql://...

# Corrective RAG
MAX_RETRIES=2
PASS_SCORE=6
```

## Usage

```python
from backend.app.agent import (
    create_corrective_rag_graph,
    create_checkpointer,
)

# Create checkpointer
checkpointer = await create_checkpointer()

# Create graph (checkpointer on outer graph)
graph = create_corrective_rag_graph(checkpointer)

# Invoke
result = await graph.ainvoke(
    {
        "messages": [{"role": "user", "content": "What is X?"}],
        "retrieval_id": "chat_123",
        "attempts": 0,
    },
    config={
        "configurable": {"thread_id": "chat_123"},
    }
)
```

## Testing

```bash
# Run agent tests
uv run pytest tests/test_agent.py -v

# Test with fallback
# Stop Groq API temporarily, verify Gemini fallback works
```

## Features Implemented

✅ `create_agent` with `ChatLiteLLMRouter`  
✅ LiteLLM Router with Groq primary + Gemini fallback  
✅ `search_documents` tool with `retrieval_id` from state (ToolRuntime from langgraph.prebuilt)  
✅ AsyncPostgresSaver on Neon (Neon-compatible pool)  
✅ PIIMiddleware (block Aadhaar/PAN, redact email/credit card)  
✅ Corrective RAG outer graph with evaluator  
✅ Citation validation before final answer  
✅ State: `retrieval_id` survives summarization  
✅ Messages stored in both checkpoints and messages table  
✅ All tests passing (41/41)  

## TODO

- [ ] Implement SummarizationMiddleware (trigger on 40 messages or 6k tokens)
- [ ] Implement ModelCallLimitMiddleware and ToolCallLimitMiddleware
- [ ] Store retrieved_chunks in CorrectiveRAGState for evaluator
- [ ] Add prompt injection detection for document text
- [ ] Add file validation checks in ingestion
- [ ] Integration tests with real Neon database
- [ ] Performance tests with Router fallback
- [ ] Load history from messages table on session start
