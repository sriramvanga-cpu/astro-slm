"""Score any ranking against the labelled passages. fact score: 1 stated in the notes, .5 partly, 0 absent."""
import json, statistics
rows=json.load(open('results/diag/pool_labels.json')); K=json.load(open('results/diag/pool_key.json'))
G={}  # question -> fact -> {passage id: score}
for r in rows:
    ks=K[r['item']]; pid=lambda p: ks[int(p[1:])-1]
    G[r['item']]={f['fact']:{**{pid(p):.5 for p in f['part']},**{pid(p):1. for p in f['full']}} for f in r['facts']}
def got(i,P): return statistics.mean(max([g.get(p,0) for p in P]+[0]) for g in G[i].values())
def best(i,k):
    P=[]
    for _ in range(k): P.append(max(K[i],key=lambda p:got(i,P+[p])))
    return got(i,P)
