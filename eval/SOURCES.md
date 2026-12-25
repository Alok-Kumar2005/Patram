# Evaluation Dataset Sources & Licenses

> Record source URL and license for every document in the evaluation sets.
> Never commit documents whose license forbids redistribution.

## MMLongBench-Doc

**Source:** [MMLongBench-Doc GitHub](https://github.com/mayubo2333/MMLongBench-Doc)

**License:** CC-BY-NC-4.0 (Attribution-NonCommercial 4.0 International)

**Citation:**
```bibtex
@misc{ma2024mmlongbenchdocbenchmarkinglongcontextdocument,
  title={MMLongBench-Doc: Benchmarking Long-context Document Understanding with Visualizations},
  author={Ma, Yubo and Zang, Yuhang and Chen, Liangyu and others},
  year={2024},
  eprint={2407.01523},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2407.01523}
}
```

**Usage Terms:**
- Research use only
- Must attribute authors
- Non-commercial use only
- Must comply with OpenAI's Terms of Use (GPT-4o usage)

**Selected Documents:** See `eval/datasets/config.json` for selected document IDs

### Individual Documents

| Doc ID | Title | Pages | Source | License | Downloaded |
|--------|-------|-------|--------|---------|-----------|
| (from download script) | | | | | |

---

## MP-DocVQA

**Source:** [RRC DocVQA Challenge](https://www.rrc.cvc.uab.es/?ch=17&com=tasks)

**License:** Research-use-only (see original dataset policy)

**Citation:**
```bibtex
@article{tito2022hierarchical,
  title={Hierarchical multimodal transformers for Multi-Page DocVQA},
  author={Tito, Rubén and Karatzas, Dimosthenis and Valveny, Ernest},
  journal={arXiv preprint arXiv:2212.05935},
  year={2022}
}
```

**Usage Terms:**
- Research use only
- Academic and industry research permitted
- Commercial use requires dataset owner permission
- Must credit original authors

**Selected Questions:** See `eval/datasets/config.json` for selected question IDs

---

## Golden Evaluation Set

Custom curated Q&A from public Indian government documents.

| Doc ID | Title | Source URL | License | Pages | Type | Language | Answerable | Added |
|--------|-------|-----------|---------|-------|------|----------|-----------|-------|
| (populated via review_tool.py) | | | | | | | | |

### Acceptable Sources for Golden Set

✓ **Permitted:**
- Indian Government documents (public domain)
- PIB (Press Information Bureau) releases
- Ministry publications
- Parliamentary records
- Court judgments (public domain)
- Research papers with CC licenses
- Datasets with explicit research licenses

✗ **Forbidden:**
- Aadhaar documents
- PAN records
- Bank/financial statements
- Medical records
- Proprietary business documents
- Personal data

---

## Download Instructions

### MMLongBench-Doc

```bash
# Install Hugging Face datasets
pip install datasets

# Download from Hugging Face
python -c "
from datasets import load_dataset
samples = load_dataset('yubo2333/MMLongBench-Doc/data')['train']
"
```

Alternatively, download from GitHub:
- https://github.com/mayubo2333/MMLongBench-Doc/tree/main/data

### MP-DocVQA

1. Register at [RRC Portal](https://www.rrc.cvc.uab.es/?ch=17&com=tasks)
2. Download from "Downloads" section
3. Extract to `eval/cache/mp_docvqa/`

### Golden Set

Built interactively:
```bash
# Generate drafts (once LLM document reader is ready)
python eval/golden/generator.py

# Review and accept/fix drafts
python eval/golden/review_tool.py --draft

# View statistics
python eval/golden/review_tool.py --stats
```

---

## Reproducibility

All document selections use seeded random (seed=42) for reproducibility:

- **Dev split:** Used only for tuning/debugging
- **Test split:** Final evaluation, run once
- **Multi-document evaluation:** All documents indexed together to test cross-document retrieval

Generated indices are committed to git; actual PDFs/images are not (via `.gitignore`).

---

## Compliance Checklist

- [ ] All documents are from permitted sources
- [ ] No sensitive personal data (Aadhaar, PAN, medical, financial)
- [ ] Licenses reviewed and documented
- [ ] Usage terms respected (non-commercial, attribution, research-only)
- [ ] Source URLs and citations included
- [ ] Dev/test split never mixed (no test data used for tuning)
- [ ] Reproducibility seed recorded (seed=42)

---

**Last Updated:** 2026-12-25  
**Maintained By:** [GitHub Issues](https://github.com/your-repo/issues)
