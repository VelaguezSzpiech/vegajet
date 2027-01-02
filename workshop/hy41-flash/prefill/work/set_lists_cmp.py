# set_lists_cmp.py MERGED BEFORE   every decode and draft launch of the merged program against those of the decode engine 1e9e7784 (LAUNCH_RAW of the stand-ins), in order, card by card.
# Equal: kernel, sizes, barrier, every argument word. Addresses: one place there is always the same place here and back, and the shift between them is constant inside each buffer: few shifts in all. Left out: only what the decode engine does not have, vj_hy41_pre_* and vj_hy41_repack*, counted.
# The comparison has to see a changed word, a changed address and two swapped launches.
import struct,sys,itertools
import numpy as np
LO=(66<<39)+0x1000000000; HI=LO+0x1800000000
def read(p):
    b=np.fromfile(p,'u1').tobytes(); at=0
    while at<len(b):
        h=struct.unpack_from('<9I',b,at); at+=36; n=b[at:at+h[0]]; at+=h[0]; yield (n,h[1:],b[at:at+h[1]]); at+=h[1]
own=lambda n: n.startswith(b'vj_hy41_pre_') or n.startswith(b'vj_hy41_repack')
def words(x):
    n,h,k=x; k=k+bytes(-len(k)%8); return np.frombuffer(k,'<u8')
def cmp(a,b):
    if len(a)!=len(b) or not a: return '%d against %d launches'%(len(a),len(b)),0,0
    for i,(x,y) in enumerate(zip(a,b)):
        if x[0]!=y[0] or x[1]!=y[1]: return 'launch %d: %s %s against %s %s'%(i,x[0],x[1],y[0],y[1]),0,0
    u=np.concatenate([words(x) for x in a]); v=np.concatenate([words(y) for y in b]); m=(u>=LO)&(u<HI)&(v>=LO)&(v<HI)
    if (u[~m]!=v[~m]).any(): return 'word %d differs'%np.nonzero((u!=v)&~m)[0][0],0,0
    p=np.unique(np.stack([u[m],v[m]],1),axis=0)
    if len(np.unique(p[:,0]))!=len(p) or len(np.unique(p[:,1]))!=len(p): return 'an address stands for two places',0,0
    d=np.diff(p.astype('i8'),axis=1)[:,0]; runs=1+int((np.diff(d)!=0).sum()); return None if runs<=6 else '%d different shifts of the addresses'%runs,int(m.sum()),runs
bad=0
for c in range(3):
    A=list(read(f'{sys.argv[1]}.{c}')); b=list(read(f'{sys.argv[2]}.{c}')); a=[x for x in A if not own(x[0])]
    if any(own(y[0]) for y in b): print('the old engine has a prefill launch'); bad+=1
    why,n,runs=cmp(a,b); seen=None
    if not why:
        i=len(a)//2; x=list(a); k=bytearray(x[i][2]); k[-1]^=1; x[i]=(x[i][0],x[i][1],bytes(k)); s1=cmp(x,b)[0]
        x=list(a); j=next(j for j in range(len(a)//3,len(a)-1) if a[j][:2]!=a[j+1][:2]); x[j],x[j+1]=x[j+1],x[j]; s2=cmp(x,b)[0]
        x=list(a); j,o=next((j,o) for j in range(len(a)//2,len(a)) for o in range(0,len(a[j][2])-7,8) if LO<=int.from_bytes(a[j][2][o:o+8],'little')<HI); k=bytearray(a[j][2]); k[o]^=128; x[j]=(a[j][0],a[j][1],bytes(k)); s3=cmp(x,b)[0]; seen=bool(s1 and s2 and s3)
    bad+=bool(why) or not seen; print('card',c,len(a),'decode and draft launches,',len(A)-len(a),'of the prefill part left out,',n,'addresses in',runs,'shifts:',why or 'EQUAL','| planted word, swap and address seen' if seen else '| PLANTS NOT SEEN',flush=True)
print('LISTS','DIFFER' if bad else 'EQUAL to 1e9e7784'); sys.exit(bool(bad))
