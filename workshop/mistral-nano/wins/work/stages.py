import re,sys
log,ids=sys.argv[1],sys.argv[2:]
cur=None; D={}; buf=[]; tok={}
import json
for l in open(log):
    if l.startswith('VJ_M5N_RESULT'):
        d=json.loads(l.split(' ',1)[1]); last=d['id']; tok[last]=d
    m=re.match(r'run "?([^"\n]+)"?',l)
    if m: cur=m[1]; D[cur]=[]
    m=re.match(r'path rank 1 (\S+)\s+(\d+) stages\s+(\S+) us\s+(\S+) us each',l)
    if m and cur: D[cur].append((float(m[3]),m[1],int(m[2]),float(m[4])))
for i in ids:
    r=sorted(D[i],reverse=True); T=sum(x[0] for x in r); n=min(x[2] for x in r if x[2]>1)
    print('==',i,'total us',round(T),{k:tok[i][k] for k in ('prompt_tokens','prefill_ms','decode_ms')})
    for a,b,c,d in r[:26]: print(f'{100*a/T:5.1f}% {b:42}{c:6} x {d:7.2f}')
