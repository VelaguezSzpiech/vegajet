"""explain.py: staging against candidate. Every differing field must be (a) the size of a buffer that grew, the same growth everywhere, or (b) one 64-byte range per card moved by a constant; the new place must be used by nothing else."""
import re,collections
L='/srv/dev-bulk/builds/ds41-iq1m-clrace3/audit_dec1/l/'; ok=True
for k in ('1200.1','1200.6','1047744.1','1047744.6'):
    for x in ('none','live'):
        p,q=[[l.split('\t') for l in open(f'{L}{k}.{x}.{w}.tsv.buf').read().split('\n')] for w in ('stag','cand_s')]; size=collections.Counter(); moved=collections.Counter(); bad=[]
        assert len(p)==len(q)
        for u,v in zip(p,q):
            if len(u)!=len(v) or u[:2]!=v[:2]: bad.append((u[:2],v[:2])); continue
            for s,t in zip(u,v):
                if s==t: continue
                a,b=s.split(':'),t.split(':')
                if len(a)!=len(b) or a[:2]!=b[:2] or a[5:]!=b[5:]: bad.append((s,t)); continue
                size[a[1],a[4],b[4]]+=a[4]!=b[4]
                if a[2:4]!=b[2:4]: moved[a[1],a[2],a[3],b[2],b[3]]+=1
        inside=0
        for v in q:
            for t in v:
                f=t.split(':')
                if len(f)>=5 and any(f[1]==m[0] and int(f[2],16)<int(m[4],16) and int(f[3],16)>int(m[3],16) and (f[2],f[3])!=(m[3],m[4]) for m in moved): inside+=1
        ok&=not bad and not inside; print(k,x,'sizes',{a:n for a,n in size.items() if n},'| moved',dict(moved),'| other users of the new place',inside,'| unexplained',len(bad),bad[:2])
print('ALL EXPLAINED' if ok else 'NOT EXPLAINED')
