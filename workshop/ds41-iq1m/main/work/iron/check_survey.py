# 219 real tokens in card order against ram-replay: bytes must match, copy time close. Nothing here was used for the fit.
import json,sys
R='/srv/dev/projects/ds41-iq1m/'; sys.path.insert(0,R+'gate/math_engine')
from engine import ram_tier as rt, registry
S,_=registry.load_ram('ds41_iq1m_tp3'); D=R+'main/work/t1/'; P=json.load(open(R+'main/work/iron/t1_trace.json'))['placement']
seq=[]
for d in ('text','text','fit-code','fit-prose','test-code','test-prose'):  # the untimed 'time' phase reads the same text
    t={}
    for x in open(D+'split20/'+d+'/trace'):
        p,l,*i=map(int,x.split()); t.setdefault(p,[]).append(i)
    seq+= [t[p] for p in sorted(t)]
real=[]
for f in ('layers.tsv','','fit-code.tsv','fit-prose.tsv','test-code.tsv','test-prose.tsv'):
    if not f: real+=[None]*8; continue
    rows=[x.split() for x in open(D+'survey20/'+f)][1:]; s={}
    for r in rows:
        if r[1]!='head': a=s.setdefault(int(r[0]),[0,0]); a[0]+=int(r[9]); a[1]+=int(r[10])/1e3
    real+=[s[k] for k in sorted(s)]
print(len(seq),'tokens;',len(real),'timed')
# engine keeps the highest context reached; all documents stay below 60 tokens, so lent slots stay the same: replay as one stream
o=rt.replay(S,dict(placement=P,routes=seq),0)
pairs=[(b,t,*r) for b,t,r in zip(o['copied_bytes_by_token'],o['copy_us_by_token'],real) if r]
print('tokens with exactly equal bytes',sum(p[0]==p[2] for p in pairs),'of',len(pairs),'| bytes total forecast/real %.4f'%(sum(p[0] for p in pairs)/sum(p[2] for p in pairs)),'| time forecast/wait %.3f'%(sum(p[1] for p in pairs)/sum(p[3] for p in pairs)))
print('first unequal',next(((i,p[0],p[2]) for i,p in enumerate(pairs) if p[0]!=p[2]),None))
