import sys; sys.path.insert(0,'results/diag'); sys.path.insert(0,'scripts')
from hybrid import *; from lab import *
import time
FU=M['fuse words+qd']; m_=statistics.mean
def show(name,pick,ks=(3,4)):
    for k in ks: 
        P={i:pick(n,k) for n,i in enumerate(ids)}
        g=[got(i,[bm.docs[j]['id'] for j in P[i]]) for i in ids]; u=sum(bm.docs[j]['id'] not in K[i] for i in ids for j in P[i])
        print(f"{name:26s} k={k} {m_(g):.3f} all {sum(x==1 for x in g)/len(g):.0%} none {sum(x==0 for x in g)/len(g):.0%} unlab {u} words {m_(sum(len(bm.docs[j]['text'].split()) for j in P[i]) for i in ids):.0f}",flush=True)
show('fused',lambda n,k:top(FU(n),k))
def mmr(n,k,lam):
    C=list(top(FU(n),20)); s=FU(n); s=s/s.max(); P=[]
    while len(P)<k:
        j=max((c for c in C if c not in P),key=lambda c:s[c]-lam*max([float(V[c]@V[p]) for p in P]+[0])); P.append(j)
    return P
for lam in(.2,.5): show(f'fused, varied {lam}',lambda n,k:mmr(n,k,lam))
import mlx.core as mx
from wtest import load_model, head
model,tok=load_model()
YES,NO=[tok.encode(w)[0] for w in("Yes","No")]
t=time.time(); R={}
for n,i in enumerate(ids):
    R[i]={}
    for j in top(FU(n),12):
        d=bm.docs[j]
        p=tok.apply_chat_template([{"role":"user","content":f"Passage:\n[{d['title']}] {d['text']}\n\nQuestion: {D[i]['q']}\n\nDoes the passage contain facts that answer the question? Reply Yes or No."}],add_generation_prompt=True,enable_thinking=False)
        h=model.language_model.model(mx.array([p]))[:,-1]
        l=head(model,h)[0]; R[i][int(j)]=(l[YES]-l[NO]).item(); mx.clear_cache()
print('seconds per question',(time.time()-t)/len(ids),'peak GB',mx.get_peak_memory()/1e9)
json.dump(R,open('results/diag/rerank_scores.json','w'))
def rr(n,k,a,c=10):
    r=R[ids[n]]; o=sorted(r,key=lambda j:-r[j]); f=list(top(FU(n),12))
    return sorted(r,key=lambda j:-(1/(c+f.index(j))+a/(c+o.index(j))))[:k]
show('model picks only',lambda n,k:sorted(R[ids[n]],key=lambda j:-R[ids[n]][j])[:k])
for a in(.5,1,2): show(f'fused + model x{a}',lambda n,k:rr(n,k,a))
