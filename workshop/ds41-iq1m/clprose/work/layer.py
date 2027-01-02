import struct,numpy as np
def saved(f):
    d=open(f,'rb').read(); o=0; R={}
    while o<len(d): z=struct.unpack_from('<Q',d,o+40)[0]; R[d[o:o+40].rstrip(b'\0').decode()]=d[o+48:o+48+z]; o+=48+z
    return R
def rel(a,b): a,b=a.astype(float),b.astype(float); return np.linalg.norm(a-b)/np.linalg.norm(b)
