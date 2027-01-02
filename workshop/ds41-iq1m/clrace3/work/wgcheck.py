"""Launches with more threads per group than the kernel was compiled for (defect of the draft's rope table). MODULE_DIR TIMELINE..."""
import glob,re,sys,struct
def unpack(b,i): # small msgpack reader
    t=b[i]
    def seq(n,i):
        o=[]
        for _ in range(n): v,i=unpack(b,i); o.append(v)
        return o,i
    def mp(n,i):
        o={}
        for _ in range(n): k,i=unpack(b,i); v,i=unpack(b,i); o[k]=v
        return o,i
    if t<0x80: return t,i+1
    if t<0x90: return mp(t&15,i+1)
    if t<0xa0: return seq(t&15,i+1)
    if t<0xc0: n=t&31; return b[i+1:i+1+n].decode(),i+1+n
    if t in(0xc0,): return None,i+1
    if t in(0xc2,0xc3): return t==0xc3,i+1
    if t in(0xcc,0xcd,0xce,0xcf): n=1<<(t-0xcc); return int.from_bytes(b[i+1:i+1+n],'big'),i+1+n
    if t in(0xd0,0xd1,0xd2,0xd3): n=1<<(t-0xd0); return int.from_bytes(b[i+1:i+1+n],'big',signed=True),i+1+n
    if t in(0xd9,0xda,0xdb): n=1<<(t-0xd9); l=int.from_bytes(b[i+1:i+1+n],'big'); return b[i+1+n:i+1+n+l].decode(),i+1+n+l
    if t in(0xdc,0xdd): n=2 if t==0xdc else 4; return seq(int.from_bytes(b[i+1:i+1+n],'big'),i+1+n)
    if t in(0xde,0xdf): n=2 if t==0xde else 4; return mp(int.from_bytes(b[i+1:i+1+n],'big'),i+1+n)
    raise ValueError(hex(t))
def limits(d):
    o={}
    for f in glob.glob(d+'/*.hsaco'):
        b=open(f,'rb').read(); i=b.find(b'AMDGPU\0\0')
        if i<0: continue
        m,_=unpack(b,i+8)
        for k in m['amdhsa.kernels']: o[k['.name']]=k['.max_flat_workgroup_size']
    return o
if __name__=='__main__':
    L=limits(sys.argv[1]); seen={}
    for f in sys.argv[2:]:
        for l in open(f,errors='replace'):
            c=l.rstrip('\n').split('\t')
            if c[0]=='P' and len(c)>14 and c[4]!='BARRIER': seen[c[4].split('#')[0].split('@')[0],int(c[7])*int(c[13])*int(c[14])]=f
    bad=[(n,w,L[n],f) for (n,w),f in seen.items() if n in L and w>L[n]]
    print(len(L),'kernels,',len(seen),'launch shapes, not in this folder',len({n for n,_ in seen if n not in L}),'| more threads than compiled for:',bad or 'none')
