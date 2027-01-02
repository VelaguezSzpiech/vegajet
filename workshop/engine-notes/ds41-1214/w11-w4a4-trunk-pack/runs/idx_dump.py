import struct,sys
def load(p):
    b=open(p,'rb').read(); at=8
    ver,=struct.unpack_from('<I',b,at); at+=4
    n,db=struct.unpack_from('<QQ',b,at); at+=16
    out=[]
    for _ in range(n):
        l,=struct.unpack_from('<I',b,at); at+=4
        name=b[at:at+l].decode(); at+=l
        off,by,r,c=struct.unpack_from('<QQQQ',b,at); at+=32
        g,f,dt,fl=struct.unpack_from('<IIII',b,at); at+=16
        out.append((name,off,by,r,c,g,f,fl))
    return db,out
if __name__=='__main__':
    for p in sys.argv[1:]:
        db,e=load(p); print(p,db,len(e))
        for x in e:
            if len(sys.argv)>1 and ('experts.0.' in x[0] or '.experts.' not in x[0]) and 'layers.0' in x[0] or 'embed' in x[0]: print('  ',x)
