"""Is a missing fact absent from the library, or present but not found? Searches with the answer key itself (diagnosis only)."""
import sys; sys.path.insert(0,'results/diag'); sys.path.insert(0,'.')
from proxy import *
cur=score(lambda i: bm.search(D[i]['q'],k=3,draft=D[i]['draft']))
key=score(lambda i: bm.search(" ".join(Q[i]['key_facts']),k=3))
perfact=score(lambda i: [bm.search(f,k=1)[0] for f in Q[i]['key_facts']])
for lab in('all','some','none'):
    I=[i for i in Q if L[i]['notes_cover']==lab]
    print(lab,len(I),*(f"{n} {statistics.mean(s[i] for i in I):.2f}" for n,s in(('now',cur),('search with answer key',key),('one per fact',perfact))))
for k in(3,10,30,100):
    r=[]
    for i in Q:
        top={c['id'] for c in bm.search(D[i]['q'],k=k,draft=D[i]['draft'])}
        r+= [bm.search(f,k=1)[0]['id'] in top for f in Q[i]['key_facts']]
    print('best passage for a fact is in our top',k,f"{sum(r)/len(r):.0%}")
print('per-question none/some:'); 
for i in Q:
    if L[i]['notes_cover']=='none': print(i,'|',Q[i]['question'][:90],'|',[c['title'] for c in bm.search(D[i]['q'],k=3,draft=D[i]['draft'])],'| key:',sorted({bm.search(f,k=1)[0]['title'] for f in Q[i]['key_facts']}))
