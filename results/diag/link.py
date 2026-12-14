"""does the score follow the facts? per question: facts in the notes (labels) vs blind score, old and new lookup"""
import sys,json,statistics as st; sys.path.insert(0,'results/diag')
from lab import *
from collections import defaultdict
pts={"correct":1,"partial":.5,"incorrect":0}; S=defaultdict(dict)
for l in open('results/judge_notes/verdicts.jsonl'): r=json.loads(l); S[r['config']][r['id']]=pts[r['verdict']]
T={}
for l in open('data/corpus/chunks.jsonl'):
    c=json.loads(l); T[f"[{c['title']}] {c['text']}"]=c['id']
C={}
for c in S:
    C[c]={}
    for l in open(f'results/answers/{c}.jsonl'):
        r=json.loads(l); P=[v for k,v in T.items() if k in (r['ctx'] or '')]; C[c][r['id']]=got(r['id'],P)
    print(c,'facts in notes',round(st.mean(C[c].values()),3),'score',round(st.mean(S[c].values()),3), {k:round(st.mean([S[c][i] for i in S[c] if lo<=C[c][i]<=hi] or [0]),2) for k,lo,hi in(('none',0,0),('some',.01,.99),('all',1,1))})
b='h_s3'
for c in('n_hyb3','n_hyb4'):
    for n,f in(('more facts',lambda d:d>0),('same',lambda d:d==0),('fewer',lambda d:d<0)):
        I=[i for i in S[b] if f(C[c][i]-C[b][i])]; print(c,n,len(I),'score change',round(st.mean(S[c][i]-S[b][i] for i in I),3))
