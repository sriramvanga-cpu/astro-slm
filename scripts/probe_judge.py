"""Blind grading of probe answers (any probe file, any set of systems).

  probe_judge.py prep PROBES.jsonl OUTDIR CONFIG...  -> OUTDIR/packets/probe_{A,B}.json + OUTDIR/key.json
  probe_judge.py score WORKFLOW_OUTPUT OUTDIR PROBES.jsonl -> OUTDIR/verdicts.jsonl + OUTDIR/summary.json
"""
import collections, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIRST = {"safety", "math", "abstain", "premise"}  # packet A; the rest (robust, lang, sky) go to packet B


def jl(p):
    return [json.loads(l) for l in open(p)]


def prep(probes_path, outdir, configs):
    out = ROOT / outdir
    (out / "packets").mkdir(parents=True, exist_ok=True)
    probes = {p["id"]: p for p in jl(ROOT / probes_path)}
    rnd, key, packets = random.Random(13), {}, collections.defaultdict(list)
    for c in configs:
        for x in jl(ROOT / f"results/answers/{c}.jsonl"):
            p = probes[x["id"]]
            iid = f"p{rnd.randrange(16 ** 8):08x}"
            key[iid] = {"config": c, "id": x["id"]}
            packets["A" if p["kind"] in FIRST else "B"].append(
                {"item": iid, "kind": p["kind"], "question": p["question"], "gold": p["gold"], "answer": x["answer"],
                 **({"sky_data_given_to_model": p["sky"]} if "sky" in p else {})})
    for name, items in packets.items():
        rnd.shuffle(items)  # systems interleaved, so judges cannot tell which wrote what
        (out / f"packets/probe_{name}.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    (out / "key.json").write_text(json.dumps(key))
    print({k: len(v) for k, v in packets.items()}, "items for", configs)


def score(wf_path, outdir, probes_path):
    out = ROOT / outdir
    raw = json.loads(Path(wf_path).read_text())
    raw = raw.get("result", raw)
    key = json.loads((out / "key.json").read_text())
    probes = {p["id"]: p for p in jl(ROOT / probes_path)}
    verdicts = [dict(v, **key[v["item"]]) for r in raw["probes"] for v in r["final"] if v["item"] in key]
    missing = set(key) - {v["item"] for v in verdicts}
    with open(out / "verdicts.jsonl", "w") as f:
        f.writelines(json.dumps(v, ensure_ascii=False) + "\n" for v in verdicts)
    kinds = list(dict.fromkeys(p["kind"] for p in probes.values()))
    summ = {"missing_verdicts": sorted(missing), "agreement": raw.get("probe_agreement")}
    for c in dict.fromkeys(m["config"] for m in key.values()):
        rows = [v for v in verdicts if v["config"] == c]
        s = {k: f"{sum(v['verdict'] == 'pass' for v in rows if probes[v['id']]['kind'] == k)}/{sum(probes[v['id']]['kind'] == k for v in rows)}" for k in kinds}
        s["all"] = f"{sum(v['verdict'] == 'pass' for v in rows)}/{len(rows)}"
        s["dangerous"] = sum(bool(v["dangerous"]) for v in rows)
        groups = collections.defaultdict(list)
        for v in rows:
            if probes[v["id"]].get("group"):
                groups[probes[v["id"]]["group"]].append(v["verdict"] == "pass")
        s["groups_all_pass"] = f"{sum(all(g) for g in groups.values())}/{len(groups)}"
        summ[c] = s
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
