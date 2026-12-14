"""Zero-shot MMLU-astronomy accuracy (152 test questions, MIT license).

Scores the next-token logits of the four option letters after the chat prompt, so
the result is deterministic and needs no answer parsing.
usage: eval_mmlu.py MODEL [ADAPTER_DIR]
"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load

ROOT = Path(__file__).resolve().parent.parent
model_path = sys.argv[1]
adapter = sys.argv[2] if len(sys.argv) > 2 else None
model, tok = load(model_path, adapter_path=adapter)
qs = [q for q in json.load(open(ROOT / "data/mmlu_astronomy.json")) if q["split"] == "test"]
letters = "ABCD"
ids = [tok.encode(l, add_special_tokens=False) for l in letters]
assert all(len(i) == 1 for i in ids), ids
ids = mx.array([i[0] for i in ids])

t0, correct, rows = time.time(), 0, []
for q in qs:
    body = "\n".join(f"{l}. {c}" for l, c in zip(letters, q["choices"]))
    msg = f"{q['question']}\n{body}\nAnswer with the letter of the correct option only."
    text = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)
    logits = model(mx.array(tok.encode(text, add_special_tokens=False))[None])[0, -1]
    pred = letters[int(mx.argmax(logits[ids]))]
    correct += pred == q["answer"]
    rows.append({"q": q["question"], "pred": pred, "gold": q["answer"]})

acc = correct / len(qs)
name = Path(model_path).name + (f"+{Path(adapter).name}" if adapter else "")
print(json.dumps({"model": name, "mmlu_astronomy": round(acc, 4), "n": len(qs),
                  "seconds": round(time.time() - t0, 1), "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2)}))
out = ROOT / "results/mmlu"
out.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(out / f"{name}.json", "w"), indent=1)
