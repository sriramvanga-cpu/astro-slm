"""v2 teacher jobs -> colab/jobs_v2.jsonl (one passage or seed per line, with the task the teacher should do).

Targets the audited v1 failures:
  qa      : ~3000 passages never used in v1 (v1 used 700 of 19,019; most fabrications were topics it never saw)
  fp      : false-premise questions corrected from a passage (v1 had none; it accepted 42 false premises)
  safety  : Sun/eclipse safety Q&A from NASA (public domain) + Wikipedia passages (v1 had zero; it said "Yes" to sunglasses)
  unknown : fictional objects / recent news -> "I'm not aware of that" (v1 lost the base model's ability to decline)
  offtopic: non-astronomy requests -> polite redirect
Names of fictional objects are random strings from code; the teacher writes every question and answer.
"""
import json, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_QA, N_FP = 3000, 700


def nasa_passages():
    paras = [p for p in open(ROOT / "data/raw_nasa/eclipse_safety.txt").read().splitlines() if len(p.split()) > 6]
    out, cur = [], []
    for p in paras:  # ~200-word passages, like the Wikipedia chunks
        cur.append(p)
        if sum(len(x.split()) for x in cur) > 180:
            out.append(" ".join(cur)); cur = []
    if cur:
        out.append(" ".join(cur))
    return [{"id": f"nasa-safety-{i}", "title": "NASA: Eye Safety During Solar Eclipses", "heading": "Safety",
             "url": "https://science.nasa.gov/eclipses/safety/", "license": "Public domain (NASA)", "text": t} for i, t in enumerate(out)]


SAFETY_WIKI = ["w26751-1436", "w26751-1437", "w27616-1741", "w5024887-6795", "w5024887-6796", "w5024887-6797",
               "w5024887-6801", "w29722340-14194", "w29722340-14195"]


def fake_name(rnd):
    kind = rnd.choice(["comet", "mission", "star", "planet", "telescope", "asteroid", "nebula", "news"])
    L = lambda n: "".join(rnd.choice("ABCDEFGHJKLMNPRSTVWXZ") for _ in range(n))
    word = rnd.choice(["Aurelia", "Stellar Horizon", "Kestrel", "Halcyon", "Meridian Deep", "Solace", "Vantor", "Peregrine",
                       "Lumen Gate", "Corvane", "Ostara", "Brightwater", "Thalassa Reach", "Ember Line", "Calyx"])
    return kind, {
        "comet": f"comet C/{rnd.randint(2030, 2099)} {L(1)}{rnd.randint(2, 9)} ({word})",
        "mission": f"the {rnd.choice(['NASA', 'ESA', 'JAXA', 'ISRO'])} '{word}' mission to {rnd.choice(['Pluto', 'Ceres', 'Europa', 'Neptune', 'Venus', 'Titan'])}, planned for {rnd.randint(2030, 2045)}",
        "star": f"the star HD {rnd.randint(400000, 999999999)}",
        "planet": f"the exoplanet {L(3)}-{rnd.randint(2000, 9999)} {rnd.choice('bcdef')}",
        "telescope": f"the {word} Space Telescope",
        "asteroid": f"asteroid {rnd.randint(2031, 2090)} {L(2)}{rnd.randint(10, 99)}",
        "nebula": f"the {word} Nebula",
        "news": rnd.choice(["what the James Webb Space Telescope discovered last week", "yesterday's announcement from NASA",
                            "this month's biggest astronomy news", "the result of the latest rocket launch this morning",
                            "the asteroid that scientists found earlier today", "what the Mars rovers did this week"]),
    }[kind]


OFFTOPIC = ["a recipe for banana bread", "today's stock market", "my horoscope for this week", "football scores",
            "how to fix my car engine", "a good movie to watch tonight", "what my zodiac sign says about my personality",
            "how to lose weight quickly", "writing a poem about love", "learning Python programming", "the best phone to buy",
            "whether Mercury retrograde will ruin my week"]


def main():
    rnd = random.Random(2)
    chunks = [json.loads(l) for l in open(ROOT / "data/corpus/chunks.jsonl")]
    used = {json.loads(l)["chunk_id"] for l in open(ROOT / "data/sft/teacher_qa.jsonl")}
    fresh = [c for c in chunks if c["id"] not in used and len(c["text"].split()) > 60]
    intro = [c for c in fresh if c["heading"] == "Introduction"]
    body = [c for c in fresh if c["heading"] != "Introduction"]
    rnd.shuffle(intro); rnd.shuffle(body)
    qa = (intro + body)[:N_QA]  # every article's intro first (broad coverage), then random body passages
    rest = [c for c in fresh if c not in qa]
    fp = rnd.sample(rest, N_FP)
    by_id = {c["id"]: c for c in chunks}
    safety = nasa_passages() + [by_id[i] for i in SAFETY_WIKI]
    jobs = [{"job": "qa", **c} for c in qa] + [{"job": "fp", **c} for c in fp]
    jobs += [{"job": "safety", "seed": s, **c} for s in range(8) for c in safety]  # sampled 8x per passage for variety
    for i in range(320):
        kind, name = fake_name(rnd)
        jobs.append({"job": "unknown", "id": f"unknown-{i}", "kind": kind, "name": name})
    jobs += [{"job": "offtopic", "id": f"offtopic-{i}-{s}", "topic": t, "seed": s} for i, t in enumerate(OFFTOPIC) for s in range(5)]
    (ROOT / "colab").mkdir(exist_ok=True)
    with open(ROOT / "colab/jobs_v2.jsonl", "w") as f:
        f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    print({k: sum(j["job"] == k for j in jobs) for k in ["qa", "fp", "safety", "unknown", "offtopic"]}, "safety passages:", len(safety))
    assert not ({c["id"] for c in qa} & used) and not ({c["id"] for c in fp} & {c["id"] for c in qa})


if __name__ == "__main__":
    main()
