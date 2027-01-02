import sys,re,collections as C
# real passes of a FLOWL log: layer row n pos -> experts. A pass = consecutive block; new pass when layer 0 row 0 comes
P=[];cur=None
arm='start'
for s in open(sys.argv[1],errors='ignore'):
    if s.startswith('FLOWL '):
        f=s.split(); l=int(f[1]); r=int(f[2][1:]); n=int(f[3][1:]); p=int(f[4][1:]); ids=[int(x.split(':')[0]) for x in f[5:11]]
        if l==0 and r==0: cur=dict(n=n,p=p,arm=arm,e=[[None]*n for _ in range(40)]); P.append(cur)
        cur['e'][l][r]=ids
    elif 'ARM' in s or 'arm ' in s: arm=s.strip()[:70]
seen=C.OrderedDict()
for q in P: seen.setdefault((q['arm'],q['n']),[]).append(q)
for k,v in list(seen.items())[:60]: print(k,len(v),v[0]['p'],v[-1]['p'])
import pickle; pickle.dump(P,open(sys.argv[2],'wb'))
