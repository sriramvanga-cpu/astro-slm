import sys, statistics, math
sys.path.insert(0,'results/diag'); sys.path.insert(0,'.')
from proxy import *
from collections import Counter
def words(fn): return statistics.mean(sum(len(c['text'].split()) for c in fn(i)) for i in Q)
def run(name, fn):
    s = score(fn); print(f"{name:34s} cover {statistics.mean(s.values()):.3f}  notes_words {words(fn):.0f}")
for k in (2,3,4,5,6):
    run(f"draft k={k}", lambda i,k=k: bm.search(D[i]['q'], k=k, draft=D[i]['draft']))
run("question only k=3", lambda i: bm.search(D[i]['q'], k=3))
def srch(q, draft, k, dw, k1=1.5, b=0.75):
    weight = dict.fromkeys(tokens(draft), dw) | dict.fromkeys(tokens(q), 1.0)
    sc = Counter()
    for t,w in weight.items():
        for j,n in bm.post.get(t,()):
            sc[j] += w*bm.idf[t]*n*(k1+1)/(n+k1*(1-b+b*bm.len[j]/bm.avg))
    return [bm.docs[j] for j,_ in sc.most_common(k)]
for dw in (0.25,0.5,0.75,1.0):
    run(f"draft weight {dw} k=3", lambda i,dw=dw: srch(D[i]['q'],D[i]['draft'],3,dw))
for k1,b in ((1.2,0.75),(2.0,0.75),(1.5,0.4),(1.5,1.0)):
    run(f"bm25 k1={k1} b={b} k=3", lambda i,k1=k1,b=b: srch(D[i]['q'],D[i]['draft'],3,0.5,k1,b))
