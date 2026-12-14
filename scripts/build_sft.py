"""Assemble the SFT set (chat format for mlx_lm.lora) -> data/sft/{train,valid}.jsonl.

- teacher Q&A (Wikipedia-grounded) + NASA fact-sheet Q&A
- 30% of teacher examples carry "reference notes" (the source passage only, because of the 8 GB length cap) so the
  model learns to use retrieved text when it is given, and to answer alone when it is not
- drops any training question too similar to a held-out eval question (contamination guard)
"""
import json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ask import messages
from rag import BM25, context_block, tokens

MAX_TOKENS = 512  # = max_seq_length in lora.yaml (768 ran out of GPU memory on 8 GB)


def jaccard(a, b):
    a, b = set(tokens(a)), set(tokens(b))
    return len(a & b) / max(1, len(a | b))


def main():
    rnd = random.Random(0)
    teacher = [json.loads(l) for l in open(ROOT / "data/sft/teacher_qa.jsonl")]
    teacher = [t for t in teacher if not t.get("failed")]
    facts = [json.loads(l) for l in open(ROOT / "data/sft/factsheet_qa.jsonl")]
    evalq = [json.loads(l)["question"] for l in open(ROOT / "eval/questions.jsonl")]

    pairs = teacher + facts
    kept = [p for p in pairs if max(jaccard(p["q"], e) for e in evalq) < 0.5]
    print(f"{len(pairs)} pairs, {len(pairs) - len(kept)} dropped as near-duplicates of eval questions")

    bm = BM25()
    by_id = {d["id"]: d for d in bm.docs}
    rows = []
    for p in kept:
        ctx = None
        if "chunk_id" in p and rnd.random() < 0.3:
            gold = by_id[p["chunk_id"]]
            notes = [gold] + [d for d in bm.search(p["q"], 4) if d["id"] != gold["id"]][:0]  # shortcut: no distractor, 8 GB caps training at 512 tokens; add 1 on a 16 GB machine
            rnd.shuffle(notes)
            ctx = context_block(notes)
        rows.append({"messages": messages(p["q"], ctx) + [{"role": "assistant", "content": p["a"]}]})
    # drop examples over the training length cap so no answer is ever truncated
    from mlx_lm.utils import load_tokenizer
    from huggingface_hub import snapshot_download
    tok = load_tokenizer(snapshot_download("mlx-community/Qwen3.5-2B-4bit"))
    n0 = len(rows)
    rows = [r for r in rows if len(tok.apply_chat_template(r["messages"])) <= MAX_TOKENS]
    print(f"{n0 - len(rows)} examples over {MAX_TOKENS} tokens dropped")
    rnd.shuffle(rows)
    n_val = max(50, len(rows) // 20)
    for name, part in [("valid", rows[:n_val]), ("train", rows[n_val:])]:
        with open(ROOT / f"data/sft/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    print(f"train {len(rows) - n_val}, valid {n_val}, with notes {sum('Reference notes' in r['messages'][1]['content'] for r in rows)}")


if __name__ == "__main__":
    assert jaccard("Why is Mars red?", "Why is Mars red") == 1.0
    main()
