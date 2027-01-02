#!/usr/bin/env python3
"""hostptr.py TRACE ROWS ARM: which launches carry a pointer into host_stage_ (uncached host memory)? Base = selection pointer of csa_m1 minus its offset."""
import re,struct,sys,collections
T={m[1]:(int(m[2]),int(m[3],16)) for m in re.finditer(r'\{"(\w+)", (\d+)u, 0x([0-9a-f]+)ull\}',open('../src/core/kernarg_pointers.inc').read())}
F,rows,arm=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); L=[];cur=None;n=set()
for l in open(F):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M': cur=(int(t[1]),int(t[2]))
    elif t[0]=='P' and cur[1]==rows and cur[0]//1000==arm and t[4]!='BARRIER':
        k=re.sub(r'(\.v0)?(@vram)?$','',t[4]); n.add(cur); L.append((t[2],k,bytes.fromhex(t[17]),(int(t[11])-int(t[10]))/25))
lo=int(sys.argv[4],16); hi=int(sys.argv[5],16)
A=collections.defaultdict(lambda:[0,0.]); 
for r,k,a,us in L:
    if k not in T: continue
    e,p=T[k]
    for i in range(e//8):
        if p>>i&1:
            v=struct.unpack_from('<Q',a,8*i)[0]
            if lo<=v<hi: A[r,k,i][0]+=1; A[r,k,i][1]+=us
for (r,k,i),(c,u) in sorted(A.items()): print(f'card {r} {k:36} arg word {i:2} {c/len(n):6.1f} launches {u/c:7.2f} us')
