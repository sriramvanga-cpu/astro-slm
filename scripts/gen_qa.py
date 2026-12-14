"""Teacher step: an Apache-2.0 open model (Qwen3.5-4B) turns licensed passages into grounded Q&A pairs.

Resumable: skips passage ids already in the output. usage: gen_qa.py N_PASSAGES [BATCH]
"""
import json, os, random, re, sys, time
from pathlib import Path
from mlx_lm import load, batch_generate

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / os.environ.get("QA_OUT", "data/sft/teacher_qa.jsonl")
TEACHER = os.environ.get("TEACHER", "mlx-community/Qwen3.5-4B-MLX-4bit")
PROMPT = """Below is a passage from the Wikipedia article "{title}" (section: {heading}).

{text}

Write 3 question-answer pairs that curious people (beginners to amateur astronomers) might ask, which this passage answers.
Rules:
- Each question must make sense on its own, without seeing the passage (name the object or topic; never say "the passage" or "the article").
- Each answer: 2-4 sentences, friendly and clear. The first sentence answers the question directly. Use ONLY facts stated in the passage; do not add numbers or claims that are not in it.
- Vary the kinds: one "what/which" fact, one "why/how" explanation, and one practical or comparison question if the passage allows.
Output only a JSON list: [{{"q": "...", "a": "..."}}, ...]"""


def select(n, seed=0):
    """Up to 2 intro passages per article first (broad coverage), then random body passages."""
    chunks = [json.loads(l) for l in open(ROOT / "data/corpus/chunks.jsonl")]
    rnd = random.Random(seed)
    seen, intro, body = {}, [], []
    for c in chunks:
        if c["heading"] == "Introduction" and seen.get(c["title"], 0) < 2:
            seen[c["title"]] = seen.get(c["title"], 0) + 1
            intro.append(c)
        else:
            body.append(c)
    rnd.shuffle(body)
    return (intro + body)[:n]


def parse(text):
    m = re.search(r"\[.*\]", text, re.S)
    try:
        pairs = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    return [p for p in pairs if isinstance(p, dict) and len(str(p.get("q", ""))) > 10 and len(str(p.get("a", ""))) > 20
            and not re.search(r"\b(the|this) (passage|article|text)\b", p["q"] + p["a"], re.I)]


def main():
    n, bs = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 16
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["chunk_id"] for l in OUT.open()} if OUT.exists() else set()
    todo = [c for c in select(n) if c["id"] not in done]
    model, tok = load(TEACHER)
    print(f"{len(todo)} passages to do", flush=True)
    for i in range(0, len(todo), bs):
        batch, t0 = todo[i:i + bs], time.time()
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(**c)}], add_generation_prompt=True,
                                           enable_thinking=False) for c in batch]
        res = batch_generate(model, tok, prompts, max_tokens=600)
        with OUT.open("a") as f:
            for c, text in zip(batch, res.texts):
                for p in parse(text):
                    f.write(json.dumps({"chunk_id": c["id"], "title": c["title"], "url": c["url"], "license": c["license"],
                                        "q": p["q"].strip(), "a": p["a"].strip()}, ensure_ascii=False) + "\n")
                if not parse(text):
                    f.write(json.dumps({"chunk_id": c["id"], "failed": True}) + "\n")
        toks = sum(len(tok.encode(t)) for t in res.texts)
        print(f"{i + len(batch)}/{len(todo)}  {toks / (time.time() - t0):.0f} gen tok/s", flush=True)


if __name__ == "__main__":
    assert parse('x [{"q": "What is Mars made of?", "a": "Mars is a rocky planet with an iron core."}] y')
    assert not parse('[{"q": "What does the passage say about Mars?", "a": "It says Mars is rocky and red."}]')
    main()
