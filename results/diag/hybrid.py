import sys; sys.path.insert(0,'results/diag'); sys.path.insert(0,'.')
from proxy import *
import numpy as np
from dense import MiniLM, passage_vectors
m=MiniLM(); V=passage_vectors(m,bm.docs); ids=list(Q); N=len(bm.docs); ix={d['id']:n for n,d in enumerate(bm.docs)}
def emb(T): return np.concatenate([m.embed(T[i:i+16]) for i in range(0,len(T),16)])
Eq=emb([D[i]['q'] for i in ids]); Ed=emb([D[i]['draft'] for i in ids]); Eqd=emb([D[i]['q']+" "+D[i]['draft'] for i in ids])
def ranks(order,c=60):
    r=np.zeros(N); r[order]=1/(c+np.arange(len(order))); return r
BM={i:[ix[d['id']] for d in bm.search(D[i]['q'],k=200,draft=D[i]['draft'])] for i in ids}
BQ={i:[ix[d['id']] for d in bm.search(D[i]['q'],k=200)] for i in ids}
S={'q':Eq@V.T,'d':Ed@V.T,'qd':Eqd@V.T}
def top(s,k): return np.argsort(-s)[:k]
def rk(s): return ranks(np.argsort(-s)[:200])
M={'now (words)':lambda n:ranks(BM[ids[n]])}
for a in S: M[f'meaning {a}']=lambda n,a=a:S[a][n]
M['meaning q+d avg']=lambda n:S['q'][n]+S['d'][n]
M['meaning q+.5d']=lambda n:S['q'][n]+.5*S['d'][n]
M['fuse words+qd']=lambda n:ranks(BM[ids[n]])+rk(S['qd'][n])
M['fuse words+(q+d)']=lambda n:ranks(BM[ids[n]])+rk(S['q'][n]+S['d'][n])
M['fuse words+q+d']=lambda n:ranks(BM[ids[n]])+rk(S['q'][n])+rk(S['d'][n])
M['fuse words+2x(q+d)']=lambda n:ranks(BM[ids[n]])+2*rk(S['q'][n]+S['d'][n])
if __name__=='__main__':
    for k in (3,5):
        for name,f in M.items():
            P={i:top(f(n),k) for n,i in enumerate(ids)}
            s={i:cover(" ".join(bm.docs[j]['text'] for j in P[i]),Q[i]['key_facts']) for i in ids}
            g=" ".join(f"{lab} {statistics.mean(s[i] for i in ids if L[i]['notes_cover']==lab):.2f}" for lab in('all','some','none'))
            print(f"k={k} {name:20s} {statistics.mean(s.values()):.3f}  {g}  words {statistics.mean(sum(len(bm.docs[j]['text'].split()) for j in P[i]) for i in ids):.0f}")
