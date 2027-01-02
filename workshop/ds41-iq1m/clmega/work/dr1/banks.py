# banks.py: local-memory turns of one 16-byte lookup of 64 rows (8 groups of 4 banks) for several places of the 4096 table entries
import numpy as np,re,sys
src=open('../../src/core/ggml_iq_tables.hpp').read(); m=re.search(r'iq1s_grid_u16\[[^\]]*\]\s*=\s*\{(.*?)\}',src,re.S)
grid=np.array([int(x,0) for x in re.findall(r'0x[0-9a-fA-F]+|\d+',m.group(1))][:2048])
def look(L):
    a=np.fromfile(f'd{L}.bin',np.uint8).reshape(6,5120,3,50); a=a[:, :5120]
    b=a[...,2:34].astype(int); h=a[...,34:].reshape(6,5120,3,8,2).astype(int); h=h[...,0]|h[...,1]<<8
    h=np.repeat(h,4,-1); t=np.arange(32)%4
    return b|((h>>(3*t))&7)<<8, h>>15
def turns(bank,addr,dedupe=True):
    # axis 1 = rows -> groups of 64
    B=bank.reshape(6,80,64,3,32).transpose(0,1,3,4,2).reshape(-1,64); A=addr.reshape(6,80,64,3,32).transpose(0,1,3,4,2).reshape(-1,64)
    B=B[::7]; A=np.sort(A[::7],1); 
    o=0
    Bs=None
    A2=addr.reshape(6,80,64,3,32).transpose(0,1,3,4,2).reshape(-1,64)[::7]; idx=np.argsort(A2,1,kind='stable'); A=np.take_along_axis(A2,idx,1); B=np.take_along_axis(B,idx,1)
    first=np.ones_like(A,bool); 
    if dedupe: first[:,1:]=A[:,1:]!=A[:,:-1]
    c=np.stack([((B==k)&first).sum(1) for k in range(8)],1)
    return c.max(1).mean(), first.sum(1).mean()/8
for L in map(int,sys.argv[1:]):
    i,s=look(L); full=i|s<<11
    f=np.bincount(full.ravel(),minlength=4096)/full.size
    print(L,'top entries',np.round(np.sort(f)[::-1][:6]*100,1),'%')
    c={'now: byte&7':full&7,'hi3':i>>8,'byte>>3':(i>>3)&7,'byte>>5':(i>>5)&7,'xor lo hi':(i^(i>>8))&7,'xor lo,mid':(i^(i>>3))&7,'xor lo,mid,hi,s':(i^(i>>3)^(i>>6)^(i>>9)^(s*5))&7}
    # best: heaviest entries dealt to the least loaded bank
    load=np.zeros(8); place=np.zeros(4096,int); cnt=np.zeros(8,int)
    for e in np.argsort(-f):
        k=min((k for k in range(8) if cnt[k]<512),key=lambda k:load[k]); place[e]=k; load[k]+=f[e]; cnt[k]+=1
    c['dealt']=place[full]
    for n,b in c.items(): print('  %-18s turns %.2f  floor %.2f'%((n,)+turns(b,full)), 'no dedupe %.2f'%turns(b,full,False)[0])
