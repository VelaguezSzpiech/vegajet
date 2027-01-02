# hyg.py FILE [name-part]   records of a reference file: name, layer, position, dtype, shape; with a name part also the first values
import struct,sys,numpy as np
b=open(sys.argv[1],'rb').read(); at=8; pat=sys.argv[2] if len(sys.argv)>2 else None
DT={0:('f4',4),1:('i4',4),2:('i8',8),3:('f2',2)}
def recs():
    global at
    while at<len(b):
        n=struct.unpack_from('<I',b,at)[0]; name=b[at+4:at+4+n].decode(); at+=4+n
        layer,pos,dt,nd=struct.unpack_from('<iiII',b,at); at+=16
        ne=struct.unpack_from('<%dq'%nd,b,at); at+=8*nd; c=int(np.prod(ne)); t,s=DT[dt]; yield name,layer,pos,t,ne,np.frombuffer(b,t,c,at); at+=c*s
if __name__=='__main__':
    seen={}
    for name,l,p,t,ne,v in recs():
        if pat is None: seen.setdefault(name,[0,t,ne,set()]); seen[name][0]+=1; seen[name][3].add(p)
        elif pat in name: print(name,l,p,t,ne,v.ravel()[:12])
    for k,x in seen.items(): print(k,x[0],x[1],x[2],sorted(x[3])[:8])
