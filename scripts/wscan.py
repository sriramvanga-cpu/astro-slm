"""Scan weight changes with the fast NLL test (scripts/wtest.py). Each config edits the adapter's LoRA scales in memory and re-scores.
usage: wscan.py OUT.jsonl   (resumes: configs already in OUT are skipped)"""
import json, sys
from pathlib import Path
from wtest import ROOT, examples, load_model, lora_layers, margin

out = Path(sys.argv[1])
done = {json.loads(l)["name"] for l in open(out)} if out.exists() else set()
model, tok = load_model()
exs = examples(tok, "oracle", step=3)  # every 3rd question; the notes are the key facts, so this measures how faithfully the model uses good notes
LL = lora_layers(model)
base = {id(m): m.scale for ms in LL.values() for m in ms}


def setscale(layer_mult=None, kind=None, kind_mult=1.0, global_mult=1.0):
    """layer_mult: {layer: mult}; kind: only modules whose type matches (substring of their name) get kind_mult"""
    for i, l in enumerate(model.layers):
        for n, m in l.named_modules():
            if type(m).__name__ != "LoRALinear":
                continue
            f = global_mult * (layer_mult or {}).get(i, 1.0)
            if kind and kind in n:
                f *= kind_mult
            m.scale = base[id(m)] * f


configs = [("current", {})]
configs += [(f"global x{g}", dict(global_mult=g)) for g in (0.0, 0.5, 1.5, 2.0)]
configs += [(f"layer {i} off", dict(layer_mult={i: 0.0})) for i in range(16, 24)]
configs += [(f"layer {i} x2", dict(layer_mult={i: 2.0})) for i in range(16, 24)]
configs += [(f"{k} off", dict(kind=k, kind_mult=0.0)) for k in ("mlp", "linear_attn", "self_attn")]
configs += [(f"{k} x2", dict(kind=k, kind_mult=2.0)) for k in ("mlp", "linear_attn", "self_attn")]
for name, kw in configs:
    if name in done:
        continue
    setscale(**kw)
    m, per = margin(model, exs)
    with open(out, "a") as f:
        f.write(json.dumps({"name": name, "margin": m, "n": len(exs)}) + "\n")
    print(f"{name:20s} {m:.4f}", flush=True)
