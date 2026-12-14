"""Blind grading helpers.

  judge.py prep CONFIG...   -> results/judge/packets/<category>.json (answers shuffled under opaque ids) + key.json
  judge.py score WORKFLOW_OUTPUT_FILE -> results/judge/verdicts.jsonl + results/summary.json
  judge.py sky CONFIG...    -> planet recall/precision of tonight's-sky answers vs. the ephemeris (no LLM judge)
"""
import json, os, random, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / os.environ.get("JUDGE_DIR", "results/judge")  # JUDGE_DIR=results/judge_v2 keeps v1 grades intact
QUESTIONS = ROOT / os.environ.get("EVAL_FILE", "eval/questions.jsonl")
SUMMARY = ROOT / "results/summary.json" if J == ROOT / "results/judge" else J / "summary.json"


def prep(configs):
    rnd = random.Random(7)
    qs = {q["id"]: q for q in map(json.loads, open(QUESTIONS))}
    answers = {c: {r["id"]: r["answer"] for r in map(json.loads, open(ROOT / f"results/answers/{c}.jsonl"))} for c in configs}
    key, packets = {}, defaultdict(list)
    for qid, q in qs.items():
        order = configs[:]
        rnd.shuffle(order)  # judges never see which system wrote which answer
        for n, c in enumerate(order):
            item = f"{qid}#{n}"
            key[item] = c
            packets[q["category"]].append({"item": item, "question": q["question"], "reference_answer": q["reference_answer"],
                                           "key_facts": q["key_facts"], "common_errors": q["common_errors"],
                                           "answer": answers[c][qid]})
    (J / "packets").mkdir(parents=True, exist_ok=True)
    for cat, items in packets.items():
        json.dump(items, open(J / f"packets/{cat}.json", "w"), indent=1, ensure_ascii=False)
    json.dump(key, open(J / "key.json", "w"))
    print({c: len(v) for c, v in packets.items()})


def score(wf_output):
    text = Path(wf_output).read_text()
    result = json.loads(text[text.index("{"):text.rindex("}") + 1])
    result = result.get("result", result)  # task output file wraps the workflow return value
    key = json.load(open(J / "key.json"))
    qs = {q["id"]: q for q in map(json.loads, open(QUESTIONS))}
    verdicts = [v for cat in result["categories"] for v in cat["final"]]
    assert set(v["item"] for v in verdicts) == set(key), "missing or extra verdicts"
    pts = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
    by = defaultdict(lambda: defaultdict(list))
    with open(J / "verdicts.jsonl", "w") as f:
        for v in verdicts:
            qid = v["item"].split("#")[0]
            row = {**v, "id": qid, "config": key[v["item"]], "category": qs[qid]["category"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            for group in ("all", row["category"], qs[qid]["difficulty"], qs[qid]["type"]):
                by[row["config"]][group].append(row)
    summary = {c: {g: {"n": len(rs), "accuracy": round(sum(r["verdict"] == "correct" for r in rs) / len(rs), 3),
                       "score": round(sum(pts[r["verdict"]] for r in rs) / len(rs), 3),
                       "hallucination_rate": round(sum(bool(r["hallucination"]) for r in rs) / len(rs), 3)}
                   for g, rs in groups.items()} for c, groups in by.items()}
    summary["_judge_agreement"] = result.get("agreement")
    json.dump(summary, open(SUMMARY, "w"), indent=1)
    for c in by:
        print(c, summary[c]["all"])


PLANETS = ["Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]


def mentioned(text):
    return {p for p in PLANETS if p.lower() in text.lower()}


def sky(configs):
    out = {}
    for c in configs:
        rows = [json.loads(l) for l in open(ROOT / f"results/answers/{c}.jsonl")]
        hit = miss = extra = exact = 0
        for r in rows:
            said, vis = mentioned(r["answer"]), set(r["visible"])
            hit, miss, extra = hit + len(said & vis), miss + len(vis - said), extra + len(said - vis)
            exact += said == vis
        out[c] = {"n": len(rows), "recall": round(hit / max(1, hit + miss), 3), "precision": round(hit / max(1, hit + extra), 3),
                  "exact_set_match": round(exact / len(rows), 3)}
        print(c, out[c])
    json.dump(out, open(ROOT / "results/sky_summary.json", "w"), indent=1)


if __name__ == "__main__":
    assert mentioned("Look for Jupiter; Mars is not up") == {"Jupiter", "Mars"}  # shortcut: counts negated mentions as claims; read failures by hand
    {"prep": lambda: prep(sys.argv[2:]), "score": lambda: score(sys.argv[2]), "sky": lambda: sky(sys.argv[2:])}[sys.argv[1]]()
