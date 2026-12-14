"""Save the model's rough draft answer for each eval question, so retrieval changes can be tested without the model.
usage: save_drafts.py OUT.json [items.jsonl]"""
import json, os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ask import ADAPTER, DRAFT_TOKENS, MODEL, messages, screen
from rag import BM25
from mlx_lm import load, batch_generate

items = [json.loads(l) for l in open(sys.argv[2] if len(sys.argv) > 2 else ROOT / "eval/questions.jsonl")]
bm = BM25()
model, tok = load(MODEL, adapter_path=str(ROOT / ADAPTER))
out = {}
for i in range(0, len(items), 8):
    batch = items[i:i + 8]
    qs = [screen(bm, it["question"])[0] for it in batch]
    prompts = [tok.apply_chat_template(messages(q), add_generation_prompt=True, enable_thinking=False) for q in qs]
    for it, q, t in zip(batch, qs, batch_generate(model, tok, prompts, max_tokens=DRAFT_TOKENS).texts):
        out[it["id"]] = {"q": q, "draft": t}
    print(i + len(batch), flush=True)
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False)
