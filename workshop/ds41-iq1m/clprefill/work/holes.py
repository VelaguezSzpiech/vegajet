"""Holes between compute launches, by pair (last compute launch -> next one): python3 holes.py FILE.tsv
Per card: ms over the prompt, split into push of x or other copies, reduce_dir, nothing running."""
import sys
from collections import defaultdict
P=defaultdict(list);C={};M=defaultdict(list);EX=('copy','reduce_dir','stamp','kfd_memcpy_u32','gather')
for l in open(sys.argv[1]):
    t,s,r,*a=l.split()
    if t=='P' and a[1]!='BARRIER':P[int(r)].append((int(s),a[1].replace('vj_ds41_tile_','').removesuffix('@vram'),int(a[7]),int(a[8])))
    elif t=='C':C[int(s),int(r)]=tuple(map(int,a))
    elif t=='M':M[int(s)].append((a[0],int(a[1])))
def short(n):
    import re
    return re.sub(r'(gu|dn)_(q1_0|iq\w+?)_k\d+',r'\1 routed',n).replace('gu_q5k_k16','gu shared').replace('dn_q5k_k16','dn shared')
H=defaultdict(lambda:[[0.]*4 for _ in range(3)]);cnt=defaultdict(int)
for r in range(3):
    v=[]
    for s,n,x,y in P[r]:
        g0,h0,g1,h1=C[s,r];k=(h1-h0)/(g1-g0);v.append((h0+(x-g0)*k,h0+(y-g0)*k,n,s))
    v.sort();cur=None;ex=[q for q in v if q[2] in EX];j=0
    for x,y,n,s in v:
        if n in EX:continue
        if cur and x>cur[0]:
            a,b=cur[0],x
            c=[(max(a,p),min(b,q),m) for p,q,m,_ in ex[max(0,j-60):] if q>a and p<b] if False else [(max(a,p),min(b,q),m) for p,q,m,t in ex if t in(s,s-1) and q>a and p<b]
            def un(f):
                t=0;e=a
                for p,q,m in sorted(c):
                    if f(m) and q>e:t+=q-max(p,e);e=q
                return t
            co=un(lambda m:m not in('reduce_dir',));al=un(lambda m:True)
            key=(short(cur[1]),short(n),'next layer' if s!=cur[2] else '')
            for i,z in enumerate((b-a,co,al-co,b-a-al)):H[key][r][i]+=z/1e6
            if r==0:cnt[key]+=1
        if cur is None or y>cur[0]:cur=(y,n,s)
print('hole (all cards: total = copies + reduce_dir only + nothing), count on card 0')
for k,v in sorted(H.items(),key=lambda q:-max(x[0] for x in q[1])):
    if max(x[0] for x in v)<1.5:continue
    print('%-46s %4d | %s'%(' -> '.join(k[:2])+' '+k[2],cnt[k],' | '.join('%6.1f = %5.1f + %5.1f + %5.1f'%tuple(x) for x in v)))
for r in range(3):print('card',r,'sum of holes %.0f'%sum(v[r][0] for v in H.values()))
