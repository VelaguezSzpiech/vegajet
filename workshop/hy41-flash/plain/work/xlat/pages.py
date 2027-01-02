"""pages.py   weight ranges of the large launches: bytes, 2 MiB and 64 KB blocks, spread; from the real list"""
import struct,collections
mem={};R=collections.defaultdict(list)
for s in open('/srv/dev-bulk/builds/hy41/plain/xlat/t8.dump'):
    p=s.split()
    if p[0]=='MEM': mem.setdefault(p[1],[]).append((int(p[2]),int(p[3])))
    elif p[0]=='LAUNCH': R[int(p[1]),int(p[2])].append(p)
for c in mem: mem[c].sort()
import bisect
def buf(c,v):
    i=bisect.bisect_right(mem[c],(v,1<<62))-1
    if i>=0 and v<mem[c][i][0]+mem[c][i][1]: return mem[c][i]
for l in(5,6,35,41,-1):
    for p in R[0,l]:
        b=bytes.fromhex(p[8]); q=[]
        for i in range(0,len(b)//8*8,8):
            v=struct.unpack_from('<Q',b,i)[0]; m=buf('0',v)
            if m and m[1]>100000: q.append((i,hex(m[0]),'+%d'%(v-m[0]),'%.3f MB'%(m[1]/1e6),'2M blocks %d'%((m[0]+m[1]-1>>21)-(m[0]>>21)+1)))
        if q: print(l,p[3][8:],p[5],p[7],*q,sep='\n      ' if len(q)>1 else ' ')
