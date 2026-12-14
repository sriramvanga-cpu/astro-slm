"""paired comparison with a bootstrap 95% range. usage: compare.py JUDGE_DIR BASELINE"""
import json,sys,random
from collections import defaultdict
d,b=sys.argv[1:3]; S=defaultdict(dict); H=defaultdict(dict); pts={"correct":1,"partial":.5,"incorrect":0}
for l in open(f'{d}/verdicts.jsonl'):
    r=json.loads(l); S[r['config']][r['id']]=pts[r['verdict']]; H[r['config']][r['id']]=bool(r['hallucination'])
rnd=random.Random(1); ids=sorted(S[b])
for c in S:
    if c==b: continue
    out=[]
    for T in (S,H):
        x=[T[c][i]-T[b][i] for i in ids]; bs=sorted(sum(rnd.choices(x,k=len(x)))/len(x) for _ in range(4000))
        out.append(f"{sum(x)/len(x):+.3f} [{bs[100]:+.3f},{bs[3900]:+.3f}] up {sum(v>0 for v in x)} down {sum(v<0 for v in x)}")
    print(f"{c:13s} score {out[0]} | false facts {out[1]}")
