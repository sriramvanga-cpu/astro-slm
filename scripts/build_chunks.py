"""Split Wikipedia sections into ~200-word passages -> data/corpus/chunks.jsonl (used for teacher Q&A and retrieval)."""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_WORDS = 220


def passages(text):
    """Greedily pack paragraphs into passages of <= MAX_WORDS words (long paragraphs split by sentence)."""
    out, cur = [], []
    for para in re.split(r"\n\s*\n|\n", text):
        units = [para] if len(para.split()) <= MAX_WORDS else re.split(r"(?<=[.!?])\s+", para)
        for u in units:
            if cur and len(" ".join(cur + [u]).split()) > MAX_WORDS:
                out.append(" ".join(cur))
                cur = []
            cur.append(u.strip())
    if cur:
        out.append(" ".join(cur))
    return [p for p in out if len(p.split()) >= 40]  # drop stubs, captions, list fragments


def main():
    n = 0
    with open(ROOT / "data/corpus/chunks.jsonl", "w") as f:
        for line in open(ROOT / "data/corpus/wikipedia.jsonl"):
            a = json.loads(line)
            if a.get("missing"):
                continue
            for s in a["sections"]:
                for i, p in enumerate(passages(s["text"])):
                    f.write(json.dumps({"id": f"w{a['pageid']}-{n}", "title": a["title"], "heading": s["heading"],
                                        "url": a["url"], "license": a["license"], "text": p}, ensure_ascii=False) + "\n")
                    n += 1
    print(n, "chunks")


if __name__ == "__main__":
    t = "Short.\n\n" + " ".join(["word"] * 50) + ".\n" + " ".join(["x."] * 300)
    ps = passages(t)
    assert all(len(p.split()) <= MAX_WORDS for p in ps) and len(ps) >= 2, [len(p.split()) for p in ps]
    main()
