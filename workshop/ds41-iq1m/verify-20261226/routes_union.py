# routes_union.py : distinct top-6 experts per layer when B streams are batched, on recorded real routes (clprose/work/coldmem/cap), 188 resident experts per layer
import collections,random
C='/srv/dev/projects/ds41-iq1m/clprose/work/coldmem/cap/'
R=collections.defaultdict(dict)
for l in open(C+'all.trace'): a=list(map(int,l.split())); R[a[0]][a[1]]=a[2:8]
seg=[(int(a[1]),int(a[2])) for a in (l.split() for l in open(C+'segments'))]
random.seed(1)
print('texts',len(seg),'positions',sum(k for _,k in seg))
for B in (1,2,4,6,8,12,32):
    out={}
    for kind in ('different texts','neighbouring tokens of one text'):
        tot=0; n=0
        for it in range(400):
            if kind=='different texts':
                if B>len(seg): pos=[s+random.randrange(k) for s,k in (random.choice(seg) for _ in range(B))]
                else: pos=[s+random.randrange(k) for s,k in random.sample(seg,B)]
            else:
                s,k=random.choice(seg); q=random.randrange(max(1,k-B)); pos=[s+q+i for i in range(min(B,k))]
            for L in range(40):
                if any(L not in R[p] for p in pos): continue
                tot+=len(set(e for p in pos for e in R[p][L])); n+=1
        out[kind]=tot/n
    print('B=%-2d distinct experts/layer: different texts %.1f, same text in a row %.1f'%(B,out['different texts'],out['neighbouring tokens of one text']))
