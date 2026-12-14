# AstroSLM

A small astronomy assistant for beginners and amateur astronomers that runs offline on a laptop (built on an M3 with 8 GB of RAM).
It is Qwen3.5-2B (4-bit) with a 21 MB LoRA adapter, a local Wikipedia lookup, and a few things computed by code instead of the model:
Sun-safety warnings, tonight's sky, and telescope arithmetic.

## Setup

Needs an Apple Silicon Mac and Python 3.12. The first four steps need an internet connection.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Build the lookup text from Wikipedia (about 1,000 articles, not stored in this repo):

```bash
.venv/bin/python scripts/fetch_wikipedia.py && .venv/bin/python scripts/build_chunks.py
```

Download the search model and build its index (about 2 minutes):

```bash
HF_HUB_OFFLINE=0 .venv/bin/python dense.py
```

Ask one question, which downloads the base model:

```bash
HF_HUB_OFFLINE=0 .venv/bin/python ask.py "Why is Mars red?"
```

## Use

```bash
.venv/bin/python ask.py
```

```bash
.venv/bin/python ask.py --tonight 51.5 -0.13 "What can I see tonight?"
```

`--no-rag` skips the lookup. Each question is answered on its own; there is no conversation memory.

## Limits

**Do not rely on it for Sun safety.** In testing, many Sun answers were dangerous. The app prints a fixed warning above them;
trust the warning, not the answer. The warning is keyword and similarity based, so it can miss a question.

On 200 questions kept aside for final scoring it scored 0.49 (correct = 1, partly correct = ½), and about half of the answers
contained a false fact. Check anything that matters. It is only tested in English.

## How it was built

- **Data:** Wikipedia (CC BY-SA 4.0) and NASA (public domain). Question-answer pairs were written from that text by Qwen3.5-4B
  (Apache-2.0). Claude wrote the test questions and graded the answers; its text is not in the training data.
- **Training:** LoRA on the top 8 layers, on the Mac (`lora_v2*.yaml`, `scripts/`). The shipped adapter is
  `adapters/astro-v2c-s3` (the `v2c` weights at strength 3).
- **Lookup:** word search plus meaning search (`rag.py`, `dense.py`, all-MiniLM-L6-v2).
- **Results:** `results/V2_REPORT.md`. Current state and next steps: `STATUS.md`.

## Data

Downloaded and built files are not stored here:

- Wikipedia text: `scripts/fetch_wikipedia.py`, then `scripts/build_chunks.py`.
- NASA planetary fact sheet: `scripts/factsheet_qa.py`. NASA eclipse safety page: https://science.nasa.gov/eclipses/safety/
- MMLU astronomy (only for `scripts/eval_mmlu.py`): the `astronomy` set of `cais/mmlu` on Hugging Face.
- Training splits and job lists: built by `scripts/build_*.py`. The Mac subsets used for v2 training were made by hand, so a rebuild will not be identical.

Kept, because they cannot be downloaded: the teacher model's Q&A (`data/sft/teacher_*.jsonl`), the NASA safety passages and
`data/sun_examples.json`.

## Checks

```bash
.venv/bin/python eval/test_sun_warning.py
```

```bash
.venv/bin/python eval/test_rag.py
```

`eval/v3/` holds the locked test questions; read its README before using them.

## Licences

The training data includes text derived from Wikipedia, licensed CC BY-SA 4.0. The base model (Qwen3.5-2B) and search model keep
their own licences. No licence has been chosen for the code yet.
