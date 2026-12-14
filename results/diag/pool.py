import sys; sys.path.insert(0,'results/diag')
from hybrid import *
import os, random
rnd=random.Random(3); out=[]; key={}
for n,i in enumerate(ids):
    P=[]
    P+=BM[i][:8]+BQ[i][:5]
    for a,k in(('q',6),('qd',8),('d',5)): P+=list(top(S[a][n],k))
    P+=list(top(M['fuse words+(q+d)'](n),10))
    F=emb(Q[i]['key_facts'])@V.T
    for f,row in zip(Q[i]['key_facts'],F): P+=list(top(row,3))+[ix[c['id']] for c in bm.search(f,k=2)]
    P=sorted({int(p) for p in P}); rnd.shuffle(P); key[i]=[bm.docs[p]['id'] for p in P]
    out.append({'item':i,'question':Q[i]['question'],'key_facts':{f'F{k+1}':f for k,f in enumerate(Q[i]['key_facts'])},
                'passages':{f'P{k+1}':f"[{bm.docs[p]['title']}] {bm.docs[p]['text']}" for k,p in enumerate(P)}})
os.makedirs('results/diag/pool',exist_ok=True); json.dump(key,open('results/diag/pool_key.json','w'))
for k in range(0,len(out),6): json.dump(out[k:k+6],open(f'results/diag/pool/p{k//6:02d}.json','w'),ensure_ascii=False,indent=1)
print(len(out),'questions',sum(map(len,key.values()))/len(key),'passages each',sum(len(q['key_facts']) for q in Q.values()),'facts')
