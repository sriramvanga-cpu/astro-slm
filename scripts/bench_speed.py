"""Size and speed on this machine: disk size, peak memory, time-to-first-token, prefill and decode tokens/s.

usage: bench_speed.py MODEL [ADAPTER]   -> appends to results/speed.jsonl
"""
import json, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load, stream_generate

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ask import messages

PROMPTS = ["Why is Mars red?", "How do I choose my first telescope?", "What is a neutron star?",
           "Explain why the Moon has phases.", "What did the James Webb Space Telescope discover about early galaxies?"]


def disk_gb(path):
    p = Path(path)
    if not p.exists():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(path))
    return sum(f.stat().st_size for f in p.rglob("*.safetensors")) / 1e9


model_path, adapter = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
t0 = time.time()
model, tok = load(model_path, adapter_path=adapter)
load_s = time.time() - t0
rows = []
for q in PROMPTS:
    prompt = tok.apply_chat_template(messages(q), add_generation_prompt=True, enable_thinking=False)
    t0, first, last = time.time(), None, None
    for r in stream_generate(model, tok, prompt, max_tokens=256):
        first = first or time.time() - t0
        last = r
    rows.append({"ttft_s": first, "prefill_tps": last.prompt_tps, "decode_tps": last.generation_tps})
res = {"model": model_path, "adapter": adapter, "weights_gb": round(disk_gb(model_path), 2),
       "adapter_mb": round(sum(f.stat().st_size for f in Path(adapter).glob("adapters.safetensors")) / 1e6, 1) if adapter else 0,
       "load_s": round(load_s, 1), "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2)}
for k in ("ttft_s", "prefill_tps", "decode_tps"):
    vals = sorted(r[k] for r in rows[1:])  # first prompt includes kernel warm-up
    res[k] = round(vals[len(vals) // 2], 2)
print(json.dumps(res))
(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results/speed.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
