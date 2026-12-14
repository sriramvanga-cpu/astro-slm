"""Passage lookup over data/corpus/chunks.jsonl: BM25 (words only) and Hybrid (words + meaning, what ask.py uses)."""
import difflib, json, math, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STOP = set("a an the of to in on and or is are was were be by for with as at from that this it its what why how which who when where do does did can i you your my".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, path=ROOT / "data/corpus/chunks.jsonl", k1=1.5, b=0.75):
        self.docs = [json.loads(l) for l in open(path)]
        self.k1, self.b = k1, b
        self.post = defaultdict(list)  # term -> [(doc index, term freq)]
        self.len = []
        for i, d in enumerate(self.docs):
            toks = tokens(d["title"] + " " + d["text"])  # title words help "tell me about Vega" queries
            self.len.append(len(toks))
            for t, n in Counter(toks).items():
                self.post[t].append((i, n))
        self.avg = sum(self.len) / len(self.len)
        self.idf = {t: math.log(1 + (len(self.docs) - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}

        self.common = [t for t, p in self.post.items() if len(p) >= 20 and len(t) >= 5 and t.isalpha()]
        self.names = {t for d in self.docs for t in tokens(d["title"])}
        self.vocab = {t for t, p in self.post.items() if len(p) >= 20} | STOP  # everyday English, for ask.looks_english
        words = Path("/usr/share/dict/words")  # macOS/Linux word list; without it, rare real words may be "corrected"
        self.english = set(words.read_text().lower().split()) if words.exists() else set()

    def fix_spelling(self, question):
        """Correct misspelled astronomy words ("galexy" -> "galaxy"); anything uncertain is left as typed."""
        def fix(m):
            w = m[0].lower()
            if w in self.post or w in self.english:
                return m[0]
            best = difflib.get_close_matches(w, self.common, n=1, cutoff=0.75)
            return best[0] if best and best[0] in self.names and abs(len(best[0]) - len(w)) <= 2 else m[0]
        return re.sub(r"\b[a-zA-Z]{5,}\b", fix, question)

    def rank(self, query, k, draft=""):
        """indexes of the k best passages. draft: the model's own rough answer; its words find the right article when the question's words don't."""
        weight = dict.fromkeys(tokens(draft), 0.5) | dict.fromkeys(tokens(query), 1.0)
        score = Counter()
        for t, w in weight.items():
            for i, n in self.post.get(t, ()):
                score[i] += w * self.idf[t] * n * (self.k1 + 1) / (n + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return [i for i, _ in score.most_common(k)]

    def search(self, query, k=2, draft=""):
        return [self.docs[i] for i in self.rank(query, k, draft)]


class Hybrid(BM25):
    """Word search and meaning search (dense.py) merged by rank: each finds passages the other misses (results/V2_REPORT.md)."""
    def __init__(self):
        from dense import MiniLM, passage_vectors
        super().__init__()
        self.mini = MiniLM()
        self.vectors = passage_vectors(self.mini, self.docs)
        examples = json.load(open(ROOT / "data/sun_examples.json"))
        self.risky, self.harmless = (self.mini.embed(examples[k]) for k in ("risky", "harmless"))

    def like_sun_viewing(self, question):
        """True if it means something closer to known risky Sun questions than to harmless ones, even if it never says "Sun".
        Compares the 3 nearest examples of each kind."""
        v = self.mini.embed([question])[0]
        risky, harmless = (np.sort(e @ v)[-3:].mean() for e in (self.risky, self.harmless))
        return bool(risky > harmless)

    def rank(self, query, k, draft=""):
        close = np.argsort(-(self.vectors @ self.mini.embed([f"{query} {draft}"])[0]))[:200].tolist()
        score = Counter()
        for order in (super().rank(query, 200, draft), close):
            for place, i in enumerate(order):
                score[i] += 1 / (60 + place)
        return [i for i, _ in score.most_common(k)]


def context_block(chunks):
    return "\n\n".join(f"[{c['title']}] {c['text']}" for c in chunks)


if __name__ == "__main__":
    r = BM25().search("How long does light from the Sun take to reach Earth?")
    print([c["title"] for c in r])
    assert r, "no results"
