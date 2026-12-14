import sys; sys.path.insert(0,'results/diag')
from hybrid import *; from lab import *
I=[i for i in ids if i in G]; m_=statistics.mean
print('library ceiling (all pooled)',round(m_(got(i,K[i]) for i in I),3),' best possible 3:',round(m_(best(i,3) for i in I),3))
fs=[(i,f,max(g.values(),default=0)) for i in I for f,g in G[i].items()]
print('facts stated somewhere',sum(s==1 for *_,s in fs),'partly',sum(s==.5 for *_,s in fs),'absent',sum(s==0 for *_,s in fs),'of',len(fs))
for k in(3,4,5):
    for name,f in M.items():
        g=[];u=0
        for n,i in enumerate(ids):
            if i not in G: continue
            P=[bm.docs[j]['id'] for j in top(f(n),k)]; g.append(got(i,P)); u+=sum(p not in K[i] for p in P)
        print(f"k={k} {name:20s} {m_(g):.3f} all facts {sum(x==1 for x in g)/len(g):.0%} nothing {sum(x==0 for x in g)/len(g):.0%} unlabelled {u}")
