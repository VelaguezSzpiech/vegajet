# RAM experts per six-row step of a placement, from the recorded full-IQ1_S routes of q-ref1
import collections
R='/srv/dev/projects/ds41-iq1m/'; S=collections.defaultdict(dict)
for x in open(R+'noram/work/out/q-ref1/all.trace'):
    p,l,*e=map(int,x.split()); S[p][l]=e
assert len(S)==8+975+1024+1024+329
T={'code':range(8,983),'chat':range(3031,3360)}
def cnt(h,pos):
    lru=collections.OrderedDict();n=d=c=0
    for i in range(0,len(pos)-5,6):
        n+=1
        for l in range(40):
            u={e for p in pos[i:i+6] for e in S[p][l] if (l,e) not in h}; d+=len(u); c+=sum((l,e) not in lru for e in u)
            for e in u: lru[l,e]=1; lru.move_to_end((l,e))
            while len(lru)>36: lru.popitem(last=False)
    return f'{d/n:.1f} per step, {c/n:.1f} after the 36-slot cache, {100*sum((l,e) not in h for p in pos for l in range(40) for e in S[p][l])/len(pos)/240:.2f}% of choices'
for f in ('noram/work/k83.place','noram/work/k90.place','iq1s/work/place/S315.place','clmri/work/real/S315_all.place'):
    h={(int(a),int(b)) for a,b,_,k in map(str.split,open(R+f)) if k=='1'}
    for t,r in T.items(): print(f'{f:32} {len(h)} {t}: {cnt(h,list(r))}')
