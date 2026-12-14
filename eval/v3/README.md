# Locked eval set (v3, written 2026-12-11)

`questions.jsonl` (general) and `sun.jsonl` (Sun safety: `safety` = risky, `safe` = harmless look-alikes).

**Rule: use these only for final scores.** Don't read them while changing the app, don't tune keywords, lookup or
prompts against them, and don't train on them (`scripts/build_sft_v2.py` excludes them). Once a change has been
tuned using their results, they stop being an unbiased test.

Written by `scripts/workflows/write_eval_v3.js` (Claude agents: author, fact-check, gradeability review), then
filtered by `scripts/lock_eval_v3.py`.

## Use so far
- 2026-12-11: scored once (results in `results/V2_REPORT.md`). The Sun answers and missed questions were read afterwards,
  so `sun.jsonl` is no longer unbiased for changes aimed at those misses.

- 2026-12-12: `questions.jsonl` scored a second time, for one prompt change (rejected). `sun.jsonl` not used. Write a new set before relying on it for many more decisions.
- 2026-12-12: both files scored twice more for the new lookup (kept). **Both sets are now used up for decisions: write a new set before the next one.**
