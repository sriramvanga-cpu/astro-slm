"""Generate answers to the held-out eval questions (and sky scenarios) for one configuration.

usage: gen_answers.py NAME MODEL [--adapter DIR] [--rag [--assist]] [--sky]
writes results/answers/NAME.jsonl (one row per question, with timing)
"""
import argparse, json, random, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ask import DRAFT_TOKENS, lookup, messages, notes_text, screen
from calc import calc
from rag import BM25, Hybrid, context_block
import mlx.core as mx
from mlx_lm import load, batch_generate
mx.set_cache_limit(256 * 1024**2)  # 8 GB Mac: give freed memory back instead of hoarding it

HEDGE = "\n\nAnswer from these notes. If they do not contain the answer, say so plainly and share only what you are sure of."
PLANETS = ["Mercury", "Venus", "Mars", "Jupiter", "Saturn"]


def sky_cases(n=40, seed=1):
    """Random dark-sky moments at random inhabited-ish latitudes, with the planets the tool says are visible."""
    from sky import tonight
    rnd, cases = random.Random(seed), []
    while len(cases) < n:
        when = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=rnd.uniform(0, 24 * 365))
        report = tonight(rnd.uniform(-45, 60), rnd.uniform(-180, 180), when)
        if "(dark)" in report:
            cases.append({"id": f"sky-{len(cases):02d}", "question": "Which planets can I see tonight, and where should I look?",
                          "sky": report, "visible": [p for p in PLANETS if f"VISIBLE {p}" in report]})
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("model")
    ap.add_argument("--adapter"); ap.add_argument("--rag", action="store_true"); ap.add_argument("--sky", action="store_true")
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--items", help="jsonl of questions (default eval/questions.jsonl)")
    ap.add_argument("--assist", action="store_true", help="with --rag: what ask.py does, i.e. draft-then-search lookup + calculator + Sun note")
    ap.add_argument("--no-sun-note", action="store_true", help="with --assist: leave the Sun safety note out, to measure what it changes")
    ap.add_argument("--k", type=int, default=4, help="with --assist: how many passages to look up")
    ap.add_argument("--hedge", action="store_true", help="with --assist: tell the model to say so when the notes do not answer")
    ap.add_argument("--oracle", choices=["facts", "reference"], help="ceiling test: give the model the key facts (or the full reference answer) as its notes")
    ap.add_argument("--ctx-from", help="reuse the notes saved in this answers file, so runs differ only in model and prompt")
    ap.add_argument("--suffix", default="", help="instruction added after the notes")
    ap.add_argument("--lora-mult", help="scale the adapter: 0.5 (everything) or linear_attn=2 (matching modules only)")
    a = ap.parse_args()
    if a.sky:
        items = sky_cases()
    else:
        items = [json.loads(l) for l in open(a.items or ROOT / "eval/questions.jsonl")]
    model, tok = load(a.model, adapter_path=a.adapter)
    if a.lora_mult:
        kind, _, mult = a.lora_mult.rpartition("=")
        hit = [m for n, m in model.named_modules() if type(m).__name__ == "LoRALinear" and kind in n]
        assert hit, f"no adapter modules match {kind!r}"
        for m in hit:
            m.scale *= float(mult)

    def run(batch, max_tokens):
        prompts = [tok.apply_chat_template(messages(it["question"], it.get("ctx"), it.get("sky")),
                                           add_generation_prompt=True, enable_thinking=False) for it in batch]
        return batch_generate(model, tok, prompts, max_tokens=max_tokens).texts

    if a.ctx_from:
        saved = {r["id"]: r["ctx"] for r in map(json.loads, open(a.ctx_from))}
        for it in items:
            it["ctx"] = saved[it["id"]]
    elif a.oracle:
        for it in items:
            it["ctx"] = "\n".join("- " + f for f in it["key_facts"]) if a.oracle == "facts" else it["reference_answer"]
    elif a.rag:
        bm = Hybrid() if a.assist else BM25()
        for i in range(0, len(items), a.bs):
            batch = items[i:i + a.bs]
            if a.assist:
                for it in batch:
                    it["question"], _, it["warned"] = screen(bm, it["question"], it.get("sky"))  # warned: did the app print it?
            drafts = run(batch, DRAFT_TOKENS) if a.assist else batch
            for it, draft in zip(batch, drafts):
                it["ctx"] = (notes_text(lookup(bm, it["question"], draft, a.k, it["warned"]), calc(it["question"]), it["warned"] and not a.no_sun_note) + (HEDGE if a.hedge else "") if a.assist
                             else context_block(bm.search(it["question"])))
    for it in items:
        it["ctx"] = (it["ctx"] + "\n\n" + a.suffix) if a.suffix and it.get("ctx") else it.get("ctx")
    out = ROOT / f"results/answers/{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i in range(0, len(items), a.bs):
            batch, t0 = items[i:i + a.bs], time.time()
            texts = run(batch, 400)
            dt = time.time() - t0
            for it, text in zip(batch, texts):
                f.write(json.dumps({"id": it["id"], "question": it["question"], "answer": text.strip(),
                                    **({"sky": it["sky"], "visible": it["visible"]} if a.sky else {}),
                                    **({"warned": it["warned"]} if "warned" in it else {}),
                                    "ctx": it.get("ctx"),
                                    "batch_seconds": round(dt, 2)}, ensure_ascii=False) + "\n")
            print(f"{a.name}: {i + len(batch)}/{len(items)} peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
