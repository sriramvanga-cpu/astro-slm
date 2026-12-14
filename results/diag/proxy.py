import json, sys, statistics
sys.path.insert(0, '.')
from rag import BM25, tokens
Q = {json.loads(l)['id']: json.loads(l) for l in open('eval/questions.jsonl')}
D = json.load(open('results/diag/dev_drafts.json'))
L = {r['item']: r for r in json.load(open('results/diag/dev_diag.json'))}
bm = BM25()
def cover(notes_text, facts):
    nt = set(tokens(notes_text)); s = []
    for f in facts:
        ft = [t for t in set(tokens(f)) if len(t) > 2 or t.isdigit()]
        s.append(sum(t in nt for t in ft) / len(ft) if ft else 1)
    return statistics.mean(s)
def score(fn):
    return {i: cover(" ".join(c['text'] for c in fn(i)), Q[i]['key_facts']) for i in Q}
if __name__ == '__main__':
    cur = score(lambda i: bm.search(D[i]['q'], k=3, draft=D[i]['draft']))
    for lab in ['all', 'some', 'none']:
        v = [cur[i] for i in Q if L[i]['notes_cover'] == lab]
        print(lab, len(v), round(statistics.mean(v), 3))
    print('mean cover current', round(statistics.mean(cur.values()), 3))
