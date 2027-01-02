import numpy as np, sys

def pack_planar(raw, R, nb, G):
    arr=np.frombuffer(raw,dtype=np.uint8).reshape(G*R,nb,176)
    out=np.zeros((G*nb,44,R),dtype=np.uint32)
    for g in range(G):
        rows=slice(g*R,(g+1)*R)
        a=arr[rows]
        for b in range(nb):
            blk=a[:,b,:]
            out[g*nb+b,0,:]=np.frombuffer(blk[:,0:4].tobytes(),dtype='<u4')
            h_scales=np.frombuffer(blk[:,4:8].tobytes(),dtype='<u4')
            h_mins=np.frombuffer(blk[:,8:12].tobytes(),dtype='<u4')
            h_extra=np.frombuffer(blk[:,12:16].tobytes(),dtype='<u4')
            sc=np.zeros((R,8),dtype=np.uint32); mn=np.zeros((R,8),dtype=np.uint32)
            for gi in range(8):
                shift=(gi&3)*8; extra=0 if gi<4 else 15; base=63^extra; start=shift+(0 if gi<4 else 2)
                sc[:,gi]=((h_scales>>start)&base)|((h_extra>>shift)&extra)
                mn[:,gi]=((h_mins>>start)&base)|((h_extra>>(shift+4))&extra)
            S=np.zeros((R,3),dtype=np.uint32)
            for i in range(15):
                v=sc[:,i] if i<8 else mn[:,i-8]
                S[:,i%3] |= (v & 63) << (6*(i//3))
            lm15=mn[:,7]
            S[:,0]|=(lm15&3)<<30; S[:,1]|=((lm15>>2)&3)<<30; S[:,2]|=((lm15>>4)&3)<<30
            out[g*nb+b,1:4,:]=S.T
            qs=blk[:,48:176]; qh=blk[:,16:48]
            for s in range(8):
                qbase=(s>>1)*32; nsh=4*(s&1)
                q=np.zeros((R,32),dtype=np.uint32)
                for l in range(4):
                    idx=qbase+l*8+np.arange(8)
                    q[:,l*8:l*8+8]=((qs[:,idx]>>nsh)&0xF) | (((qh[:,l*8+np.arange(8)]>>s)&1)<<4)
                W=np.zeros((R,5),dtype=np.uint32)
                for c in range(30):
                    i=c//6; f=c%6; bit=(f&1)*16+5*(f>>1)
                    W[:,i] |= q[:,c] << bit
                for i in range(5):
                    W[:,i] |= ((q[:,30]>>i)&1)<<15
                    W[:,i] |= ((q[:,31]>>i)&1)<<31
                out[g*nb+b,4+5*s:4+5*s+5,:]=W.T
    return out.astype('<u4').tobytes()

if __name__=='__main__':
    src,dst,R,nb,G=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
    raw=open(src,'rb').read(); assert len(raw)==R*nb*G*176,(len(raw),R*nb*G*176)
    out=pack_planar(raw,R,nb,G)
    open(dst,'wb').write(out)
    print('packed',dst,len(out))
