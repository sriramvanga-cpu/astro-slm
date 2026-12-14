import sys, re, statistics, math
sys.path.insert(0,'results/diag'); sys.path.insert(0,'.')
from proxy import *
from collections import Counter
def sents(text): return [s for s in re.split(r'(?<=[.!?])\s+', text) if len(s.split())>=4]
def pick(i, pool_k, budget, dw=0.5, per_doc=None):
    q, dr = D[i]['q'], D[i]['draft']
    docs = bm.search(q, k=pool_k, draft=dr)
    w = dict.fromkeys(tokens(dr), dw) | dict.fromkeys(tokens(q), 1.0)
    cand = []
    for r,d in enumerate(docs):
        for s in sents(d['text']):
            st = Counter(tokens(s)); 
            sc = sum(wt*bm.idf.get(t,0)*(1 if st[t] else 0) for t,wt in w.items() if t in st)
            sc = sc/ math.sqrt(len(s.split())+5) * (1.15 if r==0 else 1)
            cand.append((sc, s, d['title']))
    cand.sort(reverse=True); out=[]; n=0
    for sc,s,t in cand:
        if n+len(s.split())>budget: continue
        out.append({'text':s}); n+=len(s.split())
    return out
for pool in (3,5,8,12):
    for budget in (250,400,550):
        fn=lambda i,p=pool,b=budget: pick(i,p,b)
        s=score(fn); print(f"pool {pool:2d} budget {budget}: cover {statistics.mean(s.values()):.3f}")
