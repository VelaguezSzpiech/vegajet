"""dep.py  which neighbouring launches touch the same non-weight memory: buffers named in the arguments, layers 5 (sparse), 6 (window), 11 (Engram)"""
import struct,bisect,collections
mem=[];R=collections.defaultdict(list)
for s in open('/srv/dev-bulk/builds/hy41/plain/xlat/t8.dump'):
    p=s.split()
    if p[1]!='0': continue
    if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
    else: R[int(p[2])].append(p)
mem.sort(); names={}
def bufs(p):
    b=bytes.fromhex(p[8]); o={}
    for i in range(0,len(b)//8*8,8):
        v=struct.unpack_from('<Q',b,i)[0]; k=bisect.bisect_right(mem,(v,1<<62))-1
        if k>=0 and v<sum(mem[k]): o.setdefault(k,[]).append((i,v-mem[k][0]))
    return o
use=collections.Counter()
for l in R:
    for p in R[l]:
        for k in bufs(p): use[k]+=1
for l in(5,6,11):
    print('layer',l); L=R[l]; B=[bufs(p) for p in L]
    for i,p in enumerate(L):
        out=[]
        for d in(1,2):
            if i+d<len(L):
                c=[k for k in B[i] if k in B[i+d] and mem[k][1]<4e6 and use[k]>3]; out.append('+%d %s: %s'%(d,L[i+d][3][8:],' '.join('%d B'%mem[k][1]+str([x[1] for x in B[i][k]][:4])+'->'+str([x[1] for x in B[i+d][k]][:4]) for k in c) or 'NOTHING SHARED'))
        print('  ',p[3][8:],p[4],'|',' | '.join(out))
