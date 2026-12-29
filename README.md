# Pagelvo

*Built by Raithymon.*

A pure Python/PyTorch codebase trained **100% from scratch** on your local CUDA GPU or Kaggle free GPU T4 (no Ollama, no external pretrained models).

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

### 4. Query, Study Diagrams & Deep Research Locally
Place `pagelvo_model.pt` in `library/pagelvo_model.pt` (or project root):

```bash
python brain.py study
python brain.py sections
python brain.py deep "jailbreak defenses"
python brain.py live "transformers" 4
python brain.py timeline "transformers"
python brain.py ask "Who built you?"
python brain.py ask "How does the buck converter regulate voltage?"
```

### 5. Use It in the Browser
`ui.py` puts all of this on one local page and needs no extra packages:

```bash
python ui.py                              # http://127.0.0.1:7860
python ui.py --host 0.0.0.0 --port 8000   # reachable from other machines: there is no password
```

- **Ask** what something is, how it works or why, about one diagram ("Explain Figure 1"), a whole paper ("Summarise this paper", "Evaluate this paper") or two things side by side. Follow up with "Why?", "Tell me more" or "Explain it more simply".
- **Attach a PDF** with the + button or drop it on the page. Pagelvo reads it with its figures and answers about it.
- **Check every statement:** a number opens the passage it comes from in the panel on the right, with the sentence marked.
- **Come back to a chat:** they are kept in `library/chats.db`. Ctrl+Shift+O starts a new one, Ctrl+Shift+S opens and closes the sidebar.
- **Research, Upload & Library, Evaluation:** compare papers or draft a design plan, learn PDFs or a reading list, correct domains, and follow the evaluation history.

Uploaded PDFs are kept in `library/uploads/`, which is gitignored with the rest of `library/`.

The answers are put together by `explain.py` from sentences of your papers, with a page behind each of them. The network ranks those sentences by meaning; it does not write new ones. What the papers do not say is refused.

## Growth Ladder

| Stage | Trigger | Local domain params | PagelvoNet architecture |
|---|---|---|---|
| 0 · Seed | 0 PDFs (identity & skills only) | 0 | `d_model=128`, 2+2 layers, vocab `1,024` (~1.2M params) |
| 1 · Sprout | 1+ PDFs | Up to 2,500 vocab + weights | `d_model=192`, 3+3 layers, vocab `3,072` (~4M params) |
| 2 · Apprentice | 5+ PDFs, 30+ pages, eval ≥ 45% | Up to 8,000 vocab + weights | `d_model=256`, 4+4 layers, vocab `6,144` (~11M params) |
| 3 · Researcher | 20+ PDFs, 150+ pages, eval ≥ 55% | Up to 24,000 bigrams + weights | `d_model=384`, 6+6 layers, vocab `12,288` (~30M params) |
| 4 · Specialist | 50+ PDFs, 400+ pages, eval ≥ 65% | Up to 60,000 bigrams + weights | `d_model=512`, 8+8 layers, vocab `20,480` (~66M params) |
| 5 · DeepResearch | 50+ PDFs, 400+ pages, eval ≥ 70% | Up to 60,000 bigrams + weights | `d_model=512`, 8+8 layers, `max_len=512`, vocab `24,576`, relation & evidence heads |

## Files

| File | Role |
|---|---|
| `model.py` | From-scratch `PagelvoNet` (multimodal Transformer + pointer-copy + vision patches + relation/evidence heads), `PagelvoTokenizer`, and `grow_from()` |
| `llm_backend.py` | Optional local 4B/8B GGUF connector (`llama-server` / `llama-cpp-python`) with automatic fallback to `PagelvoNet` + `explain.py` |
| `deep_research.py` | 5-step cross-document deep research: chapter/section notes, topic matching, agreement/conflict/evidence evaluation, and testable candidate hypotheses |
| `train.py` | Standalone CUDA / Kaggle T4 / Colab GPU & TPU trainer for `PagelvoNet` |
| `train_qlora.py` | QLoRA fine-tuner for open-weight 4B/8B models (default `Qwen/Qwen3-4B`, Apache-2.0) on Pagelvo's dataset |
| `train_on_kaggle.ipynb` | Kaggle GPU T4 & Google Colab notebook for from-scratch `PagelvoNet` |
| `train_frontier_kaggle.ipynb` | Kaggle GPU T4 & Google Colab notebook for QLoRA fine-tuning + `Q4_K_M` GGUF export |
| `brain.py` | Seed identity/skills, SQLite + FTS5 + dense memory, checkpoint runtime, evaluation, CLI |
| `explain.py` | Works out what a question asks for and explains it from the papers: definition, how it works, the diagram, why it matters, limits |
| `ui.py` | Local web page and JSON API on top of `brain.py`, standard library only |
| `domain.py` | Evaluation-gated TF-IDF + LogisticRegression domain model |
| `reader.py` | PDF parsing into sections, passages, tables, and cropped figures (with RapidOCR for scans) |
| `make_dataset.py` | Exports `dataset.zip` (`manifest.json`, `corpus.txt`, `train.jsonl`, `val.jsonl`, `retrieval.jsonl`) |
