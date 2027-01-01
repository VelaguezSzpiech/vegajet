# suffix_speed.py : suffix-only drafting in tok/s, with the MEASURED step time per row count at 1M (p1m, step minus the draft model's time)
import importlib.util,sys,io,contextlib,re,collections
spec=importlib.util.spec_from_file_location('s','/srv/dev/projects/ds41-iq1m/verify-20261226/suffix.py')
src=open(spec.origin).read(); src=src[:src.index("kind=lambda")]; exec(src)
MS={1:14.72,2:20.70,3:24.25,4:28.43,5:32.70,6:37.30}
def sim(ids,r,W,NMIN,cap):
    idx={}; done=0; p=r; ms=0; NMAX=16
    while p<len(ids):
        while done<p-1:
            for n in range(NMIN,NMAX+1):
                if done-n+1>=0: idx[tuple(ids[done-n+1:done+1])]=done
            done+=1
        prop=[]
        for n in range(NMAX,NMIN-1,-1):
            j=idx.get(tuple(ids[p-n:p]))
            if j is not None: prop=ids[j+1:j+min(W,cap(n))]; break
        a=0
        while a<len(prop) and p+a<len(ids)-1 and ids[p+a]==prop[a]: a+=1
        ms+=MS[1+len(prop)]; p+=a+1
    return len(ids)-r, ms
kind=lambda n:re.match(r'[a-z]+',n)[0]
print('plain decoding at these costs: %.1f tok/s'%(1000/MS[1]))
for name,cap in (('always 5 drafts',lambda n:6),('length by match (n=2:1 draft, 3:2, 4+:3, 6+:5)',lambda n:2 if n<3 else 3 if n<4 else 4 if n<6 else 6)):
    for NMIN in (2,3,5,8):
        R=collections.defaultdict(lambda:[0,0])
        for k,(ids,r) in T.items():
            w,ms=sim(ids,r,6,NMIN,cap); e=R[kind(k)]; e[0]+=w; e[1]+=ms
        print('%-48s min_match=%d  '%(name,NMIN)+'  '.join('%s %.1f'%(k,1000*e[0]/e[1]) for k,e in sorted(R.items())))
