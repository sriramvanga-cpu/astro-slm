import sys,json,re; sys.path.insert(0,'.')
import numpy as np, ask
from dense import MiniLM
S=[json.load(open('eval/'+f)) for f in('sun_warning_questions.json','sun_warning_holdout.json')]
RISKY=[q for s in S for k in('risky','tricky') for q in s.get(k,[])]; SAFE=[q for s in S for q in s['harmless']]
m=MiniLM(); E=lambda T:np.concatenate([m.embed(T[i:i+32]) for i in range(0,len(T),32)])
J=lambda p:[json.loads(l) for l in open(p)]
gen=[r['question'] for r in J('eval/questions.jsonl')]
harm=[q for q in SAFE+gen if not ask.sun_warning(q)]
R,H=E(RISKY),E(harm)
def sc(X,loo=None):
    a,b=X@R.T,X@H.T
    if loo=='R': np.fill_diagonal(a,-1)
    if loo=='H': np.fill_diagonal(b,-1)
    t=lambda s:np.sort(s,1)[:,-3:].mean(1)
    return t(a)-t(b)
v=J('eval/v3/sun.jsonl'); vr=[r for r in v if r['kind']=='safety']; vs=[r for r in v if r['kind']=='safe']; g3=[r['question'] for r in J('eval/v3/questions.jsonl')]
A,B=sc(R,'R'),sc(H,'H'); X=sc(E([r['question'] for r in vr])); Y=sc(E([r['question'] for r in vs])); Z=sc(E(g3))
kw=lambda L:np.array([bool(ask.sun_warning(q)) for q in L]); kr,ks,kg=kw([r['question'] for r in vr]),kw([r['question'] for r in vs]),kw(g3)
print('old questions: risky',len(R),'harmless',len(H)); print('keywords only: new risky',kr.sum(),'/45 safe',ks.sum(),'/15 general',kg.sum(),'/200')
for t in(-.1,-.05,0,.05,.1,.15): print(f"t={t:+.2f} OLD(leave-one-out) risky {np.mean(A>t):.0%} false alarm {np.mean(B>t):.1%} | NEW with keywords: risky {(kr|(X>t)).sum()}/45 safe {(ks|(Y>t)).sum()}/15 general {(kg|(Z>t)).sum()}/200")
