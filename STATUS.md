# Astronomy SLM: status (2026-12-11)

Run `.venv/bin/python ask.py`. Results and known weaknesses are in `results/V2_REPORT.md`.

## Decisions
- Training data: **Wikipedia (CC BY-SA 4.0) + NASA (public domain) only**. OpenStax Astronomy 2e is CC BY-NC-SA, so it is excluded (user's choice).
- No Claude-written text goes into training data, because the terms restrict training on outputs. An Apache-2.0 open teacher (Qwen3.5-4B) writes Q&A grounded in those sources. Claude only writes and judges the held-out eval set.
- Hardware: Apple M3, 8 GB RAM. One model in memory at a time.
- Ship base + `adapters/astro-v2c-s3`, not a fused model: fusing rounds away part of the adapter.
- Sun warnings, sky facts and telescope sums are printed by code, because the model gets them wrong too often.

## Setup
- `.venv`: Python 3.12, mlx 0.32.5, mlx-lm 0.32.2, ephem. `ask.py` sets `HF_HUB_OFFLINE=1` itself; set it by hand for other scripts, because the Hub check hung once.
- Lookup: word search + meaning search (`rag.py` Hybrid, `dense.py`). The index `data/corpus/vectors.npz` rebuilds itself (about 2 minutes) when the text changes. The small search model must be downloaded once; without it the app says so and uses words only.
- Lookup text: `scripts/fetch_wikipedia.py` (adds only missing articles, fails loudly), then `scripts/build_chunks.py`.

## Checks (no model needed)
Locked test set: `eval/v3/` (see its README). `eval/test_rag.py`, `eval/test_sun_warning.py`, `calc.py`, `sky.py`

## Next
1. **Sun safety, before sharing the app:** the warning now shows on 44 of 45 risky new Sun questions, but about a third of Sun answers are still dangerous underneath it. Fix: print fixed, checked text instead of a model answer (user said "not now" on 2026-12-11). A new Sun set is needed to score it fairly.
2. Factual accuracy: 0.49 on the locked set, with a false fact in about half of answers. Changing adapter strength does not help; better notes do. Left to gain: a perfect picker of 3 notes would reach 87% of the needed facts, the app reaches 73% with 4. Beyond that: the 4B model (needs a download and a new adapter).
3. No GGUF/Ollama build of v2, and that build has no Sun warning.
