"""Answer the same items with the GGUF build through Ollama (raw mode, so the prompt is byte-identical to the MLX path).

usage: gen_ollama.py NAME ITEMS.jsonl [--model astroslm] [--rag]
writes results/answers/NAME.jsonl
"""
import argparse, json, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ask import messages
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("items"); ap.add_argument("--model", default="astroslm"); ap.add_argument("--rag", action="store_true")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(ROOT / "models/astro-slm-4bit")
    items = [json.loads(l) for l in open(a.items)]
    if a.rag:
        from rag import BM25, context_block
        bm = BM25()
        for it in items:
            it["ctx"] = context_block(bm.search(it["question"]))
    out = ROOT / f"results/answers/{a.name}.jsonl"
    with out.open("w") as f:
        for i, it in enumerate(items):
            prompt = tok.apply_chat_template(messages(it["question"], it.get("ctx"), it.get("sky")), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
            body = json.dumps({"model": a.model, "prompt": prompt, "raw": True, "stream": False,
                               "options": {"temperature": 0, "num_predict": 400}}).encode()
            t0 = time.time()
            r = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", body), timeout=300))
            f.write(json.dumps({"id": it["id"], "question": it["question"], "answer": r["response"].strip(),
                                "seconds": round(time.time() - t0, 2),
                                "decode_tok_s": round(r["eval_count"] / (r["eval_duration"] / 1e9), 1)}, ensure_ascii=False) + "\n")
            print(f"{a.name}: {i + 1}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
