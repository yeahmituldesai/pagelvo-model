# Pagelvo

*Built by Raithymon.*

A pure Python/PyTorch codebase trained **100% from scratch** on your local CUDA GPU or Kaggle free GPU T4 (no UI, no Ollama, no external pretrained models).

At **Stage 0 (Seed)**, Pagelvo knows only its name (**Pagelvo**), its creator (**Built by Raithymon**), its purpose, and the core skills needed to perform its tasks. As PDFs are ingested and evaluated, Pagelvo expands its local domain model, BPE subword vocabulary, Transformer width (`d_model`), depth, and total parameters.

## Setup (VS Code + CUDA)

```bash
pip install -r requirements.txt
python brain.py status
```

To enable Apify web scraping, keep your token in a local gitignored `.env` file (or Kaggle Secrets on Kaggle — **never commit `.env` or tokens to GitHub**):

```env
APIFY_API_TOKEN=your_apify_token_here
```

Scrape a topic or URL directly into Pagelvo's library, or run end-to-end topic / paper-list PDF research (Apify search → PDF download → scan & crop figures → evaluate):

```bash
python brain.py scrape "buck converter control design" power_electronics
python brain.py research "attention is all you need" transformers 3
python brain.py research my_paper_list.pdf my_domain 5
```

## Workflow (VS Code → GitHub → Kaggle T4)

### 1. Stage 0 — Seed (0 PDFs)
Train the initial ~1.2M-parameter `PagelvoNet` from scratch on identity (`Pagelvo`, `Built by Raithymon`), purpose, and core skills:

```bash
python make_dataset.py
python train.py --data dataset.zip --out pagelvo_model.pt
```

### 2. Ingest PDFs & Evaluate
Organize PDFs in domain folders (or pass individual PDFs):

```text
pdfs/power_electronics/paper1.pdf
pdfs/control_systems/book1.pdf
```

```bash
python brain.py learn pdfs/
python brain.py eval
python brain.py status
```

### 3. Grow & Train on Kaggle GPU T4
Push this repo to GitHub and connect the GitHub repo to a Kaggle Notebook (Accelerator: **GPU T4**), or run `make_dataset.py` and run `train_on_kaggle.ipynb` / `train.py`:

```bash
python make_dataset.py
python train.py --data dataset.zip --resume pagelvo_model.pt --out pagelvo_model.pt
```

`train.py` loads the previous `pagelvo_model.pt`, expands the BPE tokenizer without shifting old token IDs, widens/deepens `PagelvoNet` via `grow_from()`, replays seed identity rows and freshly paired answerable/unanswerable questions in every batch, and evaluates before vs. after on held-back rows. On `GATE: HOLD`, a checkpoint you resumed from is never overwritten: the new one is saved next to it as `pagelvo_model.hold.pt`.

`GATE: PROMOTE` requires all of these, and `HOLD` names the ones that failed:

- the overall exam score is not worse than before
- `identity_ok` = 1.0: four questions must each name Pagelvo and Raithymon (three are never trained on)
- `refused_ok` >= 0.8: unanswerable exam questions are refused
- `answered_ok` >= 0.8: answerable ones are not refused

`pdfs/` is gitignored so private PDFs never reach GitHub. On Kaggle, attach them as a dataset containing a `pdfs/` folder.

### 4. Query & Study Diagrams Locally
Place `pagelvo_model.pt` in `library/pagelvo_model.pt` (or project root):

```bash
python brain.py study
python brain.py ask "Who built you?"
python brain.py ask "How does the buck converter regulate voltage?"
```

## Growth Ladder

| Stage | Trigger | Local domain params | PagelvoNet architecture |
|---|---|---|---|
| 0 · Seed | 0 PDFs (identity & skills only) | 0 | `d_model=128`, 2+2 layers, vocab `1,024` (~1.2M params) |
| 1 · Sprout | 1+ PDFs | Up to 2,500 vocab + weights | `d_model=192`, 3+3 layers, vocab `3,072` (~4M params) |
| 2 · Apprentice | 5+ PDFs, 30+ pages, eval ≥ 45% | Up to 8,000 vocab + weights | `d_model=256`, 4+4 layers, vocab `6,144` (~11M params) |
| 3 · Researcher | 20+ PDFs, 150+ pages, eval ≥ 55% | Up to 24,000 bigrams + weights | `d_model=384`, 6+6 layers, vocab `12,288` (~30M params) |
| 4 · Specialist | 50+ PDFs, 400+ pages, eval ≥ 65% | Up to 60,000 bigrams + weights | `d_model=512`, 8+8 layers, vocab `20,480` (~66M params) |

## Files

| File | Role |
|---|---|
| `model.py` | From-scratch `PagelvoNet` (multimodal Transformer + pointer-copy + vision patches), `PagelvoTokenizer`, and `grow_from()` |
| `train.py` | Standalone CUDA / Kaggle T4 trainer with before/after exam and checkpoint growth |
| `train_on_kaggle.ipynb` | Kaggle GPU T4 notebook for GitHub-synced or zip-based training |
| `brain.py` | Seed identity/skills, SQLite + FTS5 + dense memory, checkpoint runtime, evaluation, CLI |
| `domain.py` | Evaluation-gated TF-IDF + LogisticRegression domain model |
| `reader.py` | PDF parsing into sections, passages, tables, and cropped figures (with RapidOCR for scans) |
| `make_dataset.py` | Exports `dataset.zip` (`manifest.json`, `corpus.txt`, `train.jsonl`, `val.jsonl`, `retrieval.jsonl`) |
