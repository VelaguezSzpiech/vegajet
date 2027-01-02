import struct, numpy as np, mmap
def index(path):
    f=open(path,'rb'); m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ); o=4; r={}
    n=len(m)
    while o+8<=n:
        if m[o:o+4]!=b'REC1': break
        l=struct.unpack_from('<I',m,o+4)[0]; name=m[o+8:o+8+l].decode(); o+=8+l
        layer,pos,dt,nd=struct.unpack_from('<iiII',m,o); o+=16
        dims=struct.unpack_from('<%dQ'%nd,m,o); o+=8*nd
        c=int(np.prod(dims)); sz=c*(2 if dt==2 else 4)
        if o+sz>n: break
        r[(name,layer,pos)]=(o,dt,dims); o+=sz
    return m,r
def get(m,rec):
    o,dt,dims=rec; return np.frombuffer(m,dtype=[np.float32,np.int32,np.float16][dt],count=int(np.prod(dims)),offset=o).reshape(dims[::-1])
