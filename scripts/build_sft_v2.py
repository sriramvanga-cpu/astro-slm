"""Assemble the v2 SFT set -> data/sft_v2/{train,valid}.jsonl (chat format, trained on the Colab T4).

Sources: v1 teacher Q&A + NASA fact sheet + v2 teacher output (data/sft/teacher_v2.jsonl, from colab/gen_v2.py).
Changes vs v1, each aimed at an audited failure:
  - notes now include distractor passages (v1: notes always held the answer -> lookup hijacked known facts)
  - safety / false-premise / unknown / off-topic examples are in the mix
  - contamination guard also covers the failure probes, not only the 186 eval questions
"""
import json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ask import messages
from rag import BM25, context_block, tokens

MAX_TOKENS = 512  # trained on the 8 GB Mac (Colab GPU allowance ran out); 2 notes are trimmed to fit, see trim()
OUT = ROOT / "data/sft_v2"


def jaccard(a, b):
    a, b = set(tokens(a)), set(tokens(b))
    return len(a & b) / max(1, len(a | b))


def choose_notes(gold, distractors, job, rnd):
    """Which reference passages does this training example show the model? Return a list of passages, or None for no notes.

    gold        : the passage the answer was written from (None for unknown/offtopic examples, which have no source)
    distractors : BM25 hits for the question from OTHER articles (most relevant first) - what retrieval would wrongly return
    job         : "qa" | "fp" | "safety" | "unknown" | "offtopic" | "factsheet"
    At inference the app shows k=2 retrieved passages, or none when lookup is off.
    """
    # The model must learn (1) to answer without notes, (2) to use notes that hold the answer, and (3) to IGNORE notes
    # that don't - v1 only ever saw (2), so irrelevant notes hijacked its answers.
    r = rnd.random()
    if gold is None:  # unknown / offtopic / factsheet: no source passage; sometimes show busy-but-useless notes
        return (distractors[:2] or None) if r < 0.25 else None
    if r < 0.55:
        return None                                # ~55%: no notes (the main eval and the app default)
    if r < 0.75:
        return [gold] + distractors[:1]            # ~20%: the inference shape, k=2, answer in one of them
    if r < 0.85:
        return [gold]                              # ~10%: answer's passage alone
    return distractors[:2] or None                 # ~15%: notes that don't hold the answer -> answer from knowledge


def trim(notes, gold, keep=150, other=60):
    """shortcut: 2 full notes (~600 tokens) don't fit the Mac's 512-token cap, so with 2 notes the answer's passage keeps
    ~150 words and the distractor ~60 (cutting the gold passage could drop facts the answer states). On a 16 GB+ GPU set
    MAX_TOKENS = 1024 and drop this."""
    if len(notes) < 2:
        return notes
    cut = lambda n, w: dict(n, text=" ".join(n["text"].split()[:w]) + " ...") if len(n["text"].split()) > w else n
    return [cut(n, keep if gold is not None and n["id"] == gold["id"] else other) for n in notes]


def load_pairs():
    rows = []
    for t in map(json.loads, open(ROOT / "data/sft/teacher_qa.jsonl")):
        if not t.get("failed"):
            rows.append({"job": "qa", "chunk_id": t["chunk_id"], "q": t["q"], "a": t["a"]})
    for t in map(json.loads, open(ROOT / "data/sft/factsheet_qa.jsonl")):
        rows.append({"job": "factsheet", "q": t["q"], "a": t["a"]})
    for r in map(json.loads, open(ROOT / "data/sft/teacher_v2.jsonl")):
        if not r.get("pairs"):
            continue
        for p in r["pairs"]:
            rows.append({"job": r["job"], "chunk_id": r["id"] if r["job"] in ("qa", "fp", "safety") else None,
                         "q": str(p["q"]).strip(), "a": str(p["a"]).strip()})
    return rows


def main():
    rnd = random.Random(0)
    rows = load_pairs()
    held_out = [json.loads(l)["question"] for f in ["eval/questions.jsonl", "eval/probes.jsonl", "eval/probes_v2.jsonl",
                                                    "eval/v3/questions.jsonl", "eval/v3/sun.jsonl"]
                if (ROOT / f).exists() for l in open(ROOT / f)]
    seen, kept = set(), []
    for r in rows:  # drop exact duplicate questions (sampled safety/offtopic jobs repeat) and eval look-alikes
        k = r["q"].lower()
        if k not in seen and max(jaccard(r["q"], e) for e in held_out) < 0.5:
            seen.add(k); kept.append(r)
    print(f"{len(rows)} pairs -> {len(kept)} after dedup + contamination guard ({len(held_out)} held-out questions)")

    bm = BM25()
    by_id = {d["id"]: d for d in bm.docs}
    nasa = {f"nasa-safety-{i}": d for i, d in enumerate(json.loads(l) for l in open(ROOT / "data/sft/nasa_safety_passages.jsonl"))}
    out = []
    for r in kept:
        gold = by_id.get(r.get("chunk_id")) or nasa.get(r.get("chunk_id"))
        gold_title = gold["title"] if gold else None
        distractors = [d for d in bm.search(r["q"], 6) if d["title"] != gold_title][:3]
        notes = choose_notes(gold, distractors, r["job"], rnd)
        if notes:
            notes = trim(list(notes), gold); rnd.shuffle(notes)  # the answer's passage is not always first
        out.append({"job": r["job"], "messages": messages(r["q"], context_block(notes) if notes else None) + [{"role": "assistant", "content": r["a"]}]})

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "models/astro-slm-4bit")
    n0 = len(out)
    n_tok = lambda m: len(tok(tok.apply_chat_template(m, tokenize=False), add_special_tokens=False)["input_ids"])  # tokenize=True returns a BatchEncoding (len 2)
    out = [o for o in out if n_tok(o["messages"]) <= MAX_TOKENS]
    print(f"{n0 - len(out)} examples over {MAX_TOKENS} tokens dropped")
    rnd.shuffle(out)
    n_val = max(100, len(out) // 25)
    OUT.mkdir(exist_ok=True)
    for name, part in [("valid", out[:n_val]), ("train", out[n_val:])]:
        with open(OUT / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps({"messages": o["messages"], "job": o["job"]}, ensure_ascii=False) + "\n" for o in part)
    mix = {}
    for o in out:
        u = o["messages"][1]["content"]
        kind = "no notes" if "Reference notes" not in u else "notes"
        mix[(o["job"], kind)] = mix.get((o["job"], kind), 0) + 1
    print(f"train {len(out) - n_val}, valid {n_val}")
    for k in sorted(mix):
        print(f"  {k[0]:10} {k[1]:9} {mix[k]}")


if __name__ == "__main__":
    assert jaccard("Why is Mars red?", "Why is Mars red") == 1.0
    _r, g, d = random.Random(1), {"id": "g", "title": "G"}, [{"id": "d1", "title": "D1"}, {"id": "d2", "title": "D2"}]
    picks = [choose_notes(g, d, "qa", _r) for _ in range(4000)]
    assert 0.50 < sum(p is None for p in picks) / 4000 < 0.60 and 0.12 < sum(p == d for p in picks) / 4000 < 0.18
    nog = [choose_notes(None, d, "unknown", _r) for _ in range(4000)]
    assert 0.20 < sum(p is not None for p in nog) / 4000 < 0.30 and all(p is None or g not in p for p in nog)
    main()
