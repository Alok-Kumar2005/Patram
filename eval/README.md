# Evaluation Infrastructure

Reproducible evaluation for Patram document QA system.

## 🚀 Quick Start

```powershell
# Setup
python eval/prepare.py --all

# Windows
eval\run_quick.bat dev          # Dev split
eval\run_quick.bat baselines    # Baseline comparison
eval\run_quick.bat experiments  # Experiments
eval\run_quick.bat all          # Complete pipeline

# Or manually
python eval/run_eval.py --dataset mmlongbench --split dev --sample-size 50
```

## 📊 Metrics

**Primary (Deterministic):**
- Retrieval: doc/page recall@1/3/5, MRR
- Answers: exact match, ANLS
- Citations: precision, recall, F1
- Abstention: precision, recall, F1, false-answer rate
- Cost: latency/query

**Secondary (DeepEval):**
- Contextual precision/recall/relevancy
- Faithfulness, answer relevancy
- GEval correctness

## 📁 Files

- `run_eval.py` - Main evaluation runner
- `metrics.py` - Metric computation
- `baselines.py` - PyMuPDF + Tesseract readers
- `experiments.py` - 8 experiments (one variable each)
- `run_quick.bat` / `run_quick.sh` - Quick runners
- `prepare.py` - Dataset preparation
- `datasets/` - Benchmark configs (seed=42)
- `golden/` - Golden Q&A set
- `cache/` - Cached outputs
- `results/` - Evaluation results
- `INTEGRATION.md` - Backend integration
- `SOURCES.md` - Licenses

## ⏳ Next Steps

1. Download datasets (MMLongBench-Doc, MP-DocVQA)
2. Create golden set via review tool
3. Run experiments
4. Run final test with Patram reader

---

**Ready for backend integration.**
