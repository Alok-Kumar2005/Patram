# Evaluation Integration Guide

This document explains how the evaluation infrastructure integrates with the Patram document QA system.

## Overview

The eval module provides:
1. **Benchmark datasets** — Public benchmarks for reproducible evaluation
2. **Golden sets** — Custom curated Q&As for validation
3. **Multi-document testing** — All documents indexed together to test cross-document retrieval

## Module Integration

### Python Imports

```python
# Document selection (seed=42)
from eval.datasets.download import setup_mmlongbench_doc, setup_mp_docvqa

# Golden set management
from eval.golden.generator import GoldenSetManager, GoldenQA, QuestionType, Language
from eval.golden.review_tool import ReviewSession

# Access configuration
import json
config = json.load(open("eval/datasets/config.json"))
mmlongbench_docs = config["datasets"]["MMLongBench-Doc"]["selected_documents"]
mp_docvqa_questions = config["datasets"]["MP-DocVQA"]["selected_questions"]
```

## Workflow Integration

### Phase 1: Document Ingestion

**When:** User uploads PDFs or selects benchmark documents

```python
from eval.datasets.download import setup_mmlongbench_doc
import json

# Get selected documents for evaluation
config = json.load(open("eval/datasets/config.json"))
dev_docs = config["datasets"]["MMLongBench-Doc"]["selected_documents"]["dev"]
test_docs = config["datasets"]["MMLongBench-Doc"]["selected_documents"]["test"]

# Download actual PDFs (externally) using IDs from config
# For MMLongBench-Doc, fetch from huggingface
# For MP-DocVQA, fetch from RRC Portal

# Ingest into vector DB (Pinecone)
# Split dev/test to separate namespaces to prevent leakage
for doc_id in dev_docs:
    # 1. Use Patram 1.5 (or Gemini) to read document
    # 2. Chunk and embed
    # 3. Index to Pinecone namespace: "eval_mmlongbench_dev"

for doc_id in test_docs:
    # Same process, but to namespace: "eval_mmlongbench_test"

# Never mix dev and test in same index during tuning
```

### Phase 2: Golden Set Creation

**When:** Creating custom evaluation set

```bash
# 1. Generate drafts using LLM reader
python eval/golden/generator.py

# 2. Human review (interactive tool shows page images)
python eval/golden/review_tool.py --draft

# Output: golden_draft.jsonl → golden.jsonl
```

**Integration with reader:**

```python
from eval.golden.generator import GoldenSetManager, GoldenQA, QuestionType, Language

manager = GoldenSetManager()

# After LLM reader generates answers for each Q&A:
qa = GoldenQA(
    id="golden_q_001",
    question="What is the main policy covered?",
    expected_answer="Healthcare reform 2024",
    doc_id="pib_2024_health_001",
    evidence_pages=[0, 2, 5],
    type=QuestionType.TEXT,
    language=Language.ENGLISH,
    answerable=True,
    verified=False,
    source_url="https://pib.gov.in/...",
    source_license="Public Domain"
)

manager.add_draft(qa)
```

### Phase 3: Evaluation

**When:** Running final evaluation on test split

```python
# 1. Load golden set (verified only)
from eval.golden.generator import GoldenSetManager
manager = GoldenSetManager()
golden_qas = manager.load_final()

# 2. Load test documents (from eval/datasets/config.json)
import json
config = json.load(open("eval/datasets/config.json"))
test_doc_ids = config["datasets"]["MMLongBench-Doc"]["selected_documents"]["test"]

# 3. For each test Q&A:
for qa in golden_qas + mp_docvqa_test_set:
    # Retrieve from Pinecone (test namespace)
    retrieved_docs = retrieval_pipeline.retrieve(qa.question, namespace="eval_test")
    
    # Use LLM reader to extract answers from retrieved docs
    answer = reader.extract_answer(
        question=qa.question,
        documents=retrieved_docs,
        evidence_pages=qa.evidence_pages
    )
    
    # Compare to expected answer
    score = evaluate(answer, qa.expected_answer)
    
    # Record metrics
    # - Exact match, F1, precision, recall
    # - Document retrieval accuracy (did we get doc_id in top-k?)
    # - Cross-document performance (for multi-doc questions)
```

## Directory Mapping

```
backend/app/
├── ingestion/              # Document reading & chunking
│   ├── pdf.py             # Uses reader adapters (Patram, Gemini)
│   └── pipeline.py        # Main ingestion pipeline
│                          # TODO: Integrate eval.datasets for benchmark intake
│
├── retrieval/             # Document retrieval & citations
│   ├── pipeline.py        # Main retrieval pipeline
│   └── pinecone_store.py  # Pinecone integration
│                          # TODO: Integrate eval config for split namespaces
│
└── agent/                 # LangChain agents & LangGraph workflows
    └── __init__.py        # Main agent definition
                          # TODO: Add evaluation task scheduler

eval/
├── datasets/              # Benchmark configurations
├── golden/                # Custom Q&A sets
├── prepare.py             # Initialize infrastructure
└── INTEGRATION.md         # This file
```

## Testing Locally

```bash
# 1. Prepare datasets (creates config.json with selections)
python eval/prepare.py --all

# 2. Download one MMLongBench document manually
# (or implement download helper)

# 3. Test reader on document
python backend/app/core/reader/gemini.py test_doc.pdf

# 4. Test chunking
python backend/app/ingestion/chunking.py test_doc.pdf

# 5. Test embedding & indexing (use Pinecone namespace "test")

# 6. Test retrieval on small golden set
# Start with 2-3 verified golden items, verify retrieval works
```

## Namespace Strategy

Use Pinecone namespaces to prevent data leakage:

| Namespace | Purpose | Access | Reuse |
|-----------|---------|--------|-------|
| `eval_mmlongbench_dev` | MMLongBench dev (7 docs) | Tuning only | Can re-query |
| `eval_mmlongbench_test` | MMLongBench test (8 docs) | Final eval only | Run once |
| `eval_mp_docvqa_val` | MP-DocVQA validation (100 Q) | Tuning | Can iterate |
| `eval_golden` | Golden set (60 Q&As) | Validation & comparison | Can iterate |
| `production` | User documents (uploaded PDFs) | Live | Each user isolated |

## Reproducibility Checklist

- [ ] Use config.json selections (seed=42)
- [ ] Never mix dev/test namespaces
- [ ] Don't re-tune hyperparameters on test results
- [ ] Record exact model versions (reader, LLM, embeddings)
- [ ] Document any data preprocessing steps
- [ ] Commit results with dataset config timestamp
- [ ] Include git commit hash in results header

## Monitoring & Logging

```python
# Log all evaluation runs with dataset context
import structlog
logger = structlog.get_logger()

logger.info(
    "evaluation_start",
    dataset="MMLongBench-Doc",
    split="test",
    config_seed=42,
    config_timestamp="2026-12-25T00:00:00Z",
    num_documents=8,
    num_questions=344,
    reader_model="patram_1_5",
    embedding_model=os.getenv("EMBED_MODEL"),
)

# ... run evaluation ...

logger.info(
    "evaluation_complete",
    dataset="MMLongBench-Doc",
    split="test",
    exact_match_score=0.75,
    f1_score=0.82,
    retrieval_accuracy=0.88,
    duration_seconds=1234,
)
```

## CI/CD Integration

```yaml
# .github/workflows/eval.yml (example)
name: Evaluation

on: [push]

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Setup Python
        uses: actions/setup-python@v4
        with:
          python-version: "3.11"
      
      - name: Install dependencies
        run: uv sync --all-extras
      
      - name: Prepare evaluation datasets
        run: python eval/prepare.py --all
      
      - name: Verify config
        run: python eval/show_stats.py
      
      - name: (Future) Run evaluation
        run: python eval/run.py --config eval/datasets/config.json --split dev
        env:
          PINECONE_API_KEY: ${{ secrets.PINECONE_API_KEY }}
          READER: patram  # or gemini for dev
```

## Future Enhancements

- [ ] `eval/run.py` — Main evaluation runner
- [ ] `eval/metrics.py` — Metric computation (exact match, F1, etc.)
- [ ] `eval/compare.py` — Compare multiple approaches
- [ ] Integration with DeepEval for structured evaluation
- [ ] Automated golden set generation from LLM reader
- [ ] Leaderboard submission helpers

## Support

- **Questions:** See AGENTS.md for project rules & architecture
- **Issues:** GitHub issues with label `eval`
- **Data:** See SOURCES.md for licenses & compliance

---

**Last Updated:** 2026-12-25  
**Integration Status:** Infrastructure ready, awaiting backend implementation
