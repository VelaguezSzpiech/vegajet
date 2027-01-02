import numpy as np, sys
rawf,binf,outf,R,nb,G=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6])
raw=np.frombuffer(open(rawf,'rb').read(),dtype=np.uint8).reshape(G*R,nb,176)
pk=np.frombuffer(open(binf,'rb').read(),dtype=np.uint8).reshape(G*R,nb,176)
assert raw.shape==pk.shape
qs=raw[:,:,48:176]; qh=raw[:,:,16:48]
q=np.zeros((G*R,nb,8,32),dtype=np.uint8)
idx8=np.arange(8)
for s in range(8):
    qbase=(s>>1)*32; nsh=4*(s&1)
    for l in range(4):
        idx=qbase+l*8+idx8
        q[:,:,s,l*8:l*8+8]=((qs[:,:,idx]>>nsh)&0xF) | (((qh[:,:,l*8+idx8]>>s)&1)<<4)
out=pk.copy()  # header stays; data overwritten
data=np.zeros((G*R,nb,16,10),dtype=np.uint8)
for t in range(16):
    gl=t>>2; chunk=t&3
    fields=np.concatenate([q[:,:,2*gl,8*chunk:8*chunk+8], q[:,:,2*gl+1,8*chunk:8*chunk+8]],axis=2) # (R,nb,16)
    b=data[:,:,t,:]
    b[:]=0
    for i in range(16):
        bit0=5*i; f=fields[:,:,i]
        for k in range(5):
            bit=bit0+k; byte=bit//8; sh=bit%8
            b[:,:,byte] |= (((f>>k)&1)<<sh).astype(np.uint8)
out[:,:,0:160]=data.reshape(G*R,nb,160)
open(outf,'wb').write(out.tobytes())
print('packed lane',outf,out.size)
