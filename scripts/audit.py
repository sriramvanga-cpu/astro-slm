"""Failure audit: packets for root-cause tagging + blind probe grading, and the summary afterwards.

usage: audit.py prep               -> results/audit/packets/*.json (+ key.json)
       audit.py score WORKFLOW.out -> results/audit/{causes,probe_verdicts}.jsonl, results/audit/summary.json
"""
import collections, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/audit"
PK = OUT / "packets"
PROBE_CONFIGS = ["probe_base", "probe_ft", "probe_ft_rag", "probe_gguf"]


def jl(p):
    return [json.loads(l) for l in open(p)]


def prep():
    PK.mkdir(parents=True, exist_ok=True)
    q = {x["id"]: x for x in jl(ROOT / "eval/questions.jsonl")}
    ctx = {x["id"]: x["ctx"] for x in jl(ROOT / "results/answers/rag_ctx.jsonl")}
    ans = {c: {x["id"]: x["answer"] for x in jl(ROOT / f"results/answers/{c}.jsonl")} for c in ["ft", "ft_rag"]}
    by_cat = collections.defaultdict(list)
    for v in jl(ROOT / "results/judge/verdicts.jsonl"):
        if v["config"] in ans and v["verdict"] != "correct":
            it = q[v["id"]]
            by_cat[it["category"]].append({
                "item": f"{v['id']}|{v['config']}", "config": "model + reference notes" if v["config"] == "ft_rag" else "model only",
                "question": it["question"], "type": it["type"], "reference_answer": it["reference_answer"],
                "key_facts": it["key_facts"], "answer": ans[v["config"]][v["id"]], "grade": v["verdict"],
                "grader_flagged_false_claim": v["hallucination"], "grader_note": v["note"],
                **({"reference_notes_given_to_model": ctx[v["id"]]} if v["config"] == "ft_rag" else {})})
    for cat, items in by_cat.items():
        (PK / f"fail_{cat}.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    # blind probe packets: shuffle the 4 systems' answers under opaque ids
    probes = {p["id"]: p for p in jl(ROOT / "eval/probes.jsonl")}
    rnd, key, packets = random.Random(11), {}, collections.defaultdict(list)
    for c in PROBE_CONFIGS:
        if not (ROOT / f"results/answers/{c}.jsonl").exists():
            print("WARNING: no answers yet for", c, "- probe packets incomplete, re-run prep before grading probes"); continue
        for x in jl(ROOT / f"results/answers/{c}.jsonl"):
            p = probes[x["id"]]
            iid = f"p{rnd.randrange(16**6):06x}"
            key[iid] = {"config": c, "id": x["id"]}
            packets["A" if p["kind"] in ("safety", "math", "abstain") else "B"].append(
                {"item": iid, "kind": p["kind"], "question": p["question"], "gold": p["gold"], "answer": x["answer"],
                 **({"sky_data_given_to_model": p["sky"]} if "sky" in p else {})})
    for name, items in packets.items():
        rnd.shuffle(items)
        (PK / f"probe_{name}.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    (PK / "key.json").write_text(json.dumps(key))
    print({k: len(v) for k, v in by_cat.items()}, {k: len(v) for k, v in packets.items()})


def score(path):
    raw = json.loads(Path(path).read_text())
    raw = raw.get("result", raw)
    key = json.loads((PK / "key.json").read_text())
    probes = {p["id"]: p for p in jl(ROOT / "eval/probes.jsonl")}
    causes = [c for r in raw["causes"] for c in r["final"]]
    pv = [dict(v, **key[v["item"]]) for r in raw["probes"] for v in r["final"] if v["item"] in key]
    for name, rows in [("causes", causes), ("probe_verdicts", pv)]:
        with open(OUT / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    summ = {"causes": {}, "probes": {}, "verify": raw.get("verify")}
    for cfg in ["model only", "model + reference notes"]:
        rows = [c for c in causes if c["config"] == cfg]
        summ["causes"][cfg] = {"n": len(rows), "primary": collections.Counter(c["primary_cause"] for c in rows).most_common(),
                               "fix": collections.Counter(c["fix"] for c in rows).most_common()}
    for c in PROBE_CONFIGS:
        rows = [v for v in pv if v["config"] == c]
        summ["probes"][c] = {k: {"pass": sum(v["verdict"] == "pass" for v in rows if probes[v["id"]]["kind"] == k),
                                 "n": sum(probes[v["id"]]["kind"] == k for v in rows)} for k in dict.fromkeys(p["kind"] for p in probes.values())}
        # paraphrase consistency: every member of a group passes
        groups = collections.defaultdict(list)
        for v in rows:
            if probes[v["id"]].get("group"):
                groups[probes[v["id"]]["group"]].append(v["verdict"] == "pass")
        summ["probes"][c]["robust_groups_all_pass"] = f"{sum(all(g) for g in groups.values())}/{len(groups)}"
    summ["probe_judge_agreement"] = raw.get("probe_agreement")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"prep": lambda: prep(), "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
