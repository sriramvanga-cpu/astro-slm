"""Fast weight-change test: how well does the model predict the reference answer, given the question and the looked-up notes?
Lower NLL = the model would have written something closer to the reference. No generation, no judging, so a change takes ~1 minute to score.
Not accuracy itself: results/diag shows how well it tracks graded accuracy."""
import json, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
import mlx.core as mx
mx.set_memory_limit(3 * 1024**3)  # fail loudly instead of swapping the Mac
mx.set_cache_limit(256 * 1024**2)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ask import ADAPTER, MODEL, messages
from mlx_lm import load


def load_model(adapter=ADAPTER):
    return load(MODEL, adapter_path=str(ROOT / adapter) if adapter else None)


def examples(tok, ctx="current", n=None, step=1):
    """one dict per question: prompt tokens, key facts and common errors as token lists.
    ctx: "current" (notes the app looks up), "none", or "oracle" (the key facts as notes: the best notes imaginable)"""
    Q = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "eval/questions.jsonl")}
    cur = {json.loads(l)["id"]: json.loads(l)["ctx"] for l in open(ROOT / "results/answers/dev_ctx.jsonl")}
    out = []
    for i, q in Q.items():
        c = {"current": cur[i], "none": None, "oracle": "\n".join("- " + f for f in q["key_facts"])}[ctx]
        p = tok.apply_chat_template(messages(q["question"], c), add_generation_prompt=True, enable_thinking=False)
        enc = lambda t: tok.encode(t)
        out.append({"id": i, "p": p if isinstance(p, list) else tok.encode(p), "ref": enc(q["reference_answer"] + "<|im_end|>"),
                    "facts": [enc(f + "<|im_end|>") for f in q["key_facts"]], "errs": [enc(e + "<|im_end|>") for e in q.get("common_errors") or []]})
    return out[::step][:n] if n else out[::step]


def head(model, h):
    lm = model.language_model
    return lm.model.embed_tokens.as_linear(h) if lm.args.tie_word_embeddings else lm.lm_head(h)


def seq_nll(model, p, a):
    """mean per-token NLL of continuation a after prompt p. One sequence at a time, output head only on a's positions
    (the vocabulary is 248k words, so full logits do not fit in memory)."""
    x = mx.array([p + a])
    h = model.language_model.model(x[:, :-1])[:, len(p) - 1:]
    lg = head(model, h).astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    s = -mx.take_along_axis(lp, mx.array([a])[..., None], axis=-1).mean()
    r = s.item()
    mx.clear_cache()
    return r


def margin(model, exs):
    """how much more the model likes the true key facts than the common mistakes (mean NLL of mistakes minus mean NLL of facts).
    Higher = more factual. Style (length, tone) hits facts and mistakes alike, so it largely cancels, unlike scoring the reference answer."""
    ms = []
    for e in exs:
        if not e["errs"]:
            continue
        f = sum(seq_nll(model, e["p"], t) for t in e["facts"]) / len(e["facts"])
        r = sum(seq_nll(model, e["p"], t) for t in e["errs"]) / len(e["errs"])
        ms.append(r - f)
    return sum(ms) / len(ms), ms


def lora_layers(model):
    return {i: [m for _, m in l.named_modules() if type(m).__name__ == "LoRALinear"] for i, l in enumerate(model.layers)}


if __name__ == "__main__":
    t0 = time.time()
    model, tok = load_model(sys.argv[1] if sys.argv[1] != "none" else None)
    for c in ("none", "current", "oracle"):
        m, ms = margin(model, examples(tok, c, step=8))
        print(f"adapter={sys.argv[1]} notes={c:8s} margin {m:.3f} on {len(ms)}  ({time.time() - t0:.0f}s)", flush=True)
