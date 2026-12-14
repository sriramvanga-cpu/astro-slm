"""Sky-tool training examples, written by our own v1 model and kept only when the ephemeris says they are right.

  build_sky_sft.py items  -> data/sky_sft/items.jsonl  (random places/times, all light conditions; none overlap the eval cases)
  (then: gen_answers.py sky_train models/astro-slm-4bit --items data/sky_sft/items.jsonl)
  build_sky_sft.py filter -> data/sky_sft/train.jsonl  (chat examples whose planet set and numbers match the sky data)
"""
import json, random, re, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/sky_sft"
PLANETS = ["Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
QUESTIONS = ["Which planets can I see tonight, and where should I look?", "What planets are up right now?",
             "Can I see any planets from here at the moment?", "Is Jupiter visible tonight?",
             "What's worth looking at in the sky right now?", "Where is Saturn tonight?"]
DECLINE = re.compile(r"not aware|don't know|do not know|do not have access|cannot know|recent news", re.I)


def items(n=480, seed=1000):  # eval uses seed 1, dark only
    from sky import tonight
    rnd, out = random.Random(seed), []
    for i in range(n):
        when = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=rnd.uniform(0, 24 * 730))
        report = tonight(rnd.uniform(-50, 65), rnd.uniform(-180, 180), when)
        out.append({"id": f"skytrain-{i:03d}", "question": rnd.choice(QUESTIONS), "sky": report,
                    "visible": [p for p in PLANETS if f"VISIBLE {p}" in report]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    print(len(out), "items;", sum(not x["visible"] for x in out), "with no planet visible")


def ok(item, answer):
    said = {p for p in PLANETS if p.lower() in answer.lower()}
    asked = {p for p in PLANETS if p in item["question"]}  # "Is Jupiter visible?" may name Jupiter to say it is not up
    if said - asked != set(item["visible"]) - asked or not set(item["visible"]) <= said | asked:
        return False
    if DECLINE.search(answer):
        return False
    if not item["visible"] and not re.search(r"\b(no|none|not)\b", answer, re.I):
        return False
    nums = set(re.findall(r"\d+(?:\.\d+)?", item["sky"]))
    return all(x in nums for x in re.findall(r"\d+(?:\.\d+)?", answer))  # no number the tool did not give


def filt():
    from ask import messages
    its = {x["id"]: x for x in map(json.loads, open(OUT / "items.jsonl"))}
    ans = [json.loads(l) for l in open(ROOT / "results/answers/sky_train.jsonl")]
    keep = [(its[a["id"]], a["answer"]) for a in ans if ok(its[a["id"]], a["answer"])]
    rows = [{"messages": messages(it["question"], None, it["sky"]) + [{"role": "assistant", "content": a}], "job": "sky"} for it, a in keep]
    (OUT / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"kept {len(keep)}/{len(ans)};", sum(not it["visible"] for it, _ in keep), "of them say no planet is up")


if __name__ == "__main__":
    # self-check of the filter
    it = {"question": "What planets are up right now?", "sky": "VISIBLE Venus: magnitude -4.1, 20 deg up in the W", "visible": ["Venus"]}
    assert ok(it, "Venus is 20 degrees up in the west.") and not ok(it, "Venus and Mars are up.") and not ok(it, "Venus is 35 degrees up.")
    assert ok({"question": "Is Jupiter visible tonight?", "sky": "VISIBLE planets: none", "visible": []}, "No, Jupiter is not up tonight.")
    {"items": items, "filter": filt}[sys.argv[1]]()
