# Auto-Tagging Support Tickets with an LLM

Automatically classify free-text customer-support tickets into the **top-3 most
relevant tags** using a Large Language Model (Claude) through **prompt
engineering** — comparing **zero-shot** and **few-shot** strategies. Prompts are
externalized for easy editing, predictions are constrained to a fixed taxonomy
via structured outputs, and everything is evaluated with ranking-aware metrics.

> **Internship Task 5 — DevelopersHub Corporation (AI/ML Engineering, Advanced).**
>
> 📓 **[`notebook.ipynb`](notebook.ipynb)** is the full section-by-section walkthrough
> (problem → data → prompt engineering → zero/few-shot evaluation → visualizations → insights),
> with outputs and figures rendered inline.

---

## 🎯 Objective

Tag support tickets into categories using an LLM, **without training a model** —
purely through prompt engineering. Implement zero-shot and few-shot
classification, output the top-3 predicted tags per ticket, compare the two
strategies, and evaluate with suitable metrics.

## 🧠 Approach / Methodology

| Component | Design |
|-----------|--------|
| **Taxonomy** ([`src/config.py`](src/config.py)) | 8 mutually-distinct categories: Billing & Payment, Login & Account Access, Bug & Technical Issue, Feature Request, How-To Question, Cancellation & Refund, Shipping & Delivery, General Feedback. |
| **Prompts** ([`prompts/`](prompts/)) | Zero-shot and few-shot **system prompts** live in editable `.txt` files; few-shot examples in an editable `.json`. Change wording without touching code. |
| **Structured outputs** ([`src/llm.py`](src/llm.py)) | The Anthropic call uses a **JSON schema** whose `tag` field is an `enum` of the taxonomy — the model **cannot** return an invalid tag, and always returns ranked `{tag, confidence}` objects. |
| **Provider abstraction** | A `Backend` protocol with two implementations: **`AnthropicBackend`** (Claude via the official SDK) and **`OfflineBackend`** (deterministic keyword scoring). The offline fallback keeps the whole project runnable, evaluable, and demoable **without an API key** — clearly labelled, never masquerading as the LLM. |
| **Top-3 output** ([`src/classifier.py`](src/classifier.py)) | Every ticket yields a ranked top-3 list with confidences. |
| **Evaluation** ([`src/evaluate.py`](src/evaluate.py)) | Ranking-aware: **Top-1 accuracy**, **Top-3 accuracy (hit rate)**, plus macro Precision / Recall / F1 and a top-1 confusion matrix. |

### Prompt-engineering decisions

- **Fixed taxonomy in the system prompt + schema `enum`** — belt and braces: the
  instruction tells the model the label space, and the structured-output schema
  *enforces* it, eliminating free-text tag drift.
- **Ranked output with confidences** — the first tag is the single best fit;
  asking for descending confidence makes the top-1 vs top-3 distinction explicit.
- **Few-shot examples** are deliberately *multi-label and slightly ambiguous*
  (e.g. a billing issue caused by a bug) to teach the model how to rank secondary
  tags, not just pick the obvious one.
- **Low effort / small max-tokens** — classification needs no deep reasoning, so
  the request is tuned for latency and cost.

## 📊 Key Results & Observations

Evaluated on 48 labelled tickets (6 per category). The table below is the
**offline keyword baseline** (reproducible with no API key); plug in an
`ANTHROPIC_API_KEY` to generate the LLM zero-shot/few-shot numbers.

| Strategy (offline baseline) | Top-1 Acc | Top-3 Acc | Precision | Recall | F1 |
|-----------------------------|:---------:|:---------:|:---------:|:------:|:--:|
| Zero-shot | 0.854 | 0.938 | 0.913 | 0.854 | 0.867 |
| Few-shot  | 0.854 | 0.938 | 0.913 | 0.854 | 0.867 |

![Strategy comparison](reports/figures/01_strategy_comparison.png)

**Observations**
- The classifier returns a **ranked top-3** of tags per ticket; **Top-3 accuracy
  (0.94) clears Top-1 (0.85)**, confirming the correct tag is almost always in the
  shortlist even when it isn't ranked first — useful for human-in-the-loop triage.
- **Structured outputs** guarantee every prediction is a valid taxonomy tag, so
  there is zero free-text tag drift to clean up.
- The offline baseline is **prompt-agnostic** (it scores keywords, not prompts),
  so zero-shot and few-shot are identical for it. The *meaningful* zero-vs-few
  comparison is produced by the Claude backend — run `python -m src.run` with a
  key set and the same table fills with real LLM numbers (few-shot typically lifts
  the harder, ambiguous tickets).

Full metrics + every ticket's top-3 predictions are written to
`reports/results.json`.

---

## 🗂️ Project Structure

```
Task-5-LLM-Support-Ticket-Tagging/
├── app.py                     # Streamlit interface
├── prompts/                   # ← editable prompt engineering lives here
│   ├── system_zero_shot.txt
│   ├── system_few_shot.txt
│   └── few_shot_examples.json
├── data/
│   └── tickets.csv            # 48 labelled support tickets
├── reports/
│   ├── results.json           # metrics + per-ticket top-3 predictions
│   └── figures/               # comparison + confusion matrices
├── src/
│   ├── config.py              # taxonomy, model, paths
│   ├── data.py                # dataset loading
│   ├── prompts.py             # builds prompts from templates
│   ├── llm.py                 # backend abstraction (Anthropic + offline)
│   ├── classifier.py          # TicketTagger (zero/few-shot, top-3)
│   ├── evaluate.py            # ranking-aware metrics
│   ├── visualize.py           # figures
│   └── run.py                 # evaluation entry point
├── tests/
│   └── test_tagging.py
├── requirements.txt
└── README.md
```

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2a. Run with Claude (real zero-shot / few-shot LLM classification)
export ANTHROPIC_API_KEY="sk-ant-..."      # Windows: setx ANTHROPIC_API_KEY "..."
python -m src.run

# 2b. Or run the no-key offline baseline (fully reproducible)
FORCE_OFFLINE=1 python -m src.run

# 3. Launch the interactive app
streamlit run app.py
```

Configuration via environment variables (see [`src/config.py`](src/config.py)):
`LLM_MODEL` (default `claude-opus-4-8`; `claude-haiku-4-5` is a cheaper option),
`LLM_EFFORT`, `FORCE_OFFLINE`.

### Programmatic use

```python
from src.classifier import TicketTagger

tagger = TicketTagger(strategy="few_shot")   # auto-selects backend
tagger.tag("I was double-charged and want a refund")
# -> [{'tag': 'Billing & Payment', 'confidence': 0.95},
#     {'tag': 'Cancellation & Refund', 'confidence': 0.61},
#     {'tag': 'Bug & Technical Issue', 'confidence': 0.20}]
```

## ✅ Testing

```bash
pytest -q
```

Tests cover dataset validity, prompt construction (taxonomy + few-shot examples),
the top-3 output contract, and baseline quality — all against the offline backend
so they need no API key.

## 🔒 Notes

- **No secrets in the repo.** The API key is read from the environment; `.env` and
  `*.key` are git-ignored.
- **Structured outputs** guarantee valid, parseable JSON constrained to the
  taxonomy — no brittle regex parsing of model text.

## 🧰 Tech Stack

`anthropic` (Claude) · `scikit-learn` · `pandas` · `matplotlib` · `streamlit` · `pytest`
