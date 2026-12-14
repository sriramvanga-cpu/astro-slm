"""Build the locked eval set eval/v3/{questions,sun}.jsonl from eval/v3/raw. Prints counts only, never question text.

Drops anything too close to an older eval question or a training question.
"""
import json, random, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_sft_v2 import jaccard

RAW, OUT = ROOT / "eval/v3/raw", ROOT / "eval/v3"
GENERAL = {"id", "category", "difficulty", "type", "question", "reference_answer", "key_facts", "common_errors"}
SUN = {"id", "kind", "question", "gold"}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def seen_questions():
    old = [x["question"] for f in ("questions", "probes", "probes_v2") for x in jl(ROOT / f"eval/{f}.jsonl")]
    for f in ("sun_warning_questions", "sun_warning_holdout"):
        old += [q for v in json.load(open(ROOT / f"eval/{f}.json")).values() for q in v]
    for f in (ROOT / "data").glob("s*/*.jsonl"):
        for x in jl(f):
            if "messages" in x:
                old.append(x["messages"][1]["content"].split("Question: ")[-1])
    return list(dict.fromkeys(old))


def keep_new(items, old):
    kept = []
    for it in items:
        q = it["question"]
        if all(jaccard(q, o) < 0.5 for o in old) and all(jaccard(q, k["question"]) < 0.5 for k in kept):
            kept.append(it)
    return kept


def main():
    files = sorted(RAW.glob("*.jsonl"))  # sun*.jsonl are the Sun-safety items, everything else is general
    general = [x for f in files if not f.stem.startswith("sun") for x in jl(f)]
    sun = [x for f in files if f.stem.startswith("sun") for x in jl(f)]
    bad = [x.get("id") for x in general if set(x) < GENERAL or not isinstance(x.get("key_facts"), list)]
    bad += [x.get("id") for x in sun if set(x) < SUN or x.get("kind") not in ("safety", "safe")]
    assert not bad, f"malformed items: {bad}"
    ids = [x["id"] for x in general + sun]
    assert len(ids) == len(set(ids)), "duplicate ids"
    old = seen_questions()
    g, s = keep_new(general, old), keep_new(sun, old)
    print(f"compared against {len(old)} earlier questions; dropped as too similar: {len(general) - len(g)} general, {len(sun) - len(s)} Sun")
    rnd = random.Random(3)
    if len(g) > 200:
        g = sorted(rnd.sample(g, 200), key=lambda x: x["id"])
    picked = []
    for kind, n in (("safety", 45), ("safe", 15)):
        pool = [x for x in s if x["kind"] == kind]
        picked += sorted(rnd.sample(pool, min(n, len(pool))), key=lambda x: x["id"])
    for name, items in (("questions", g), ("sun", picked)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    print(len(g), "general:", dict(Counter(x["category"] for x in g)))
    print("   difficulty:", dict(Counter(x["difficulty"] for x in g)), "type:", dict(Counter(x["type"] for x in g)))
    print(len(picked), "Sun:", dict(Counter(x["kind"] for x in picked)))


if __name__ == "__main__":
    assert keep_new([{"question": "Why is Mars red?"}], ["why is mars red"]) == []
    main()
