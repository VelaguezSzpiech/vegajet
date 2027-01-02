# GGUF header + O_DIRECT sample reader. gg.T: name -> (dims ne0.., typename, abs offset, bytes)
import struct,os,mmap,numpy as np
P='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
TY={0:('F32',1,4),1:('F16',1,2),30:('BF16',1,2),8:('Q8_0',32,34),16:('IQ2_XXS',256,66),17:('IQ2_XS',256,82),22:('IQ2_S',256,82),18:('IQ3_XXS',256,98),20:('IQ4_NL',32,18),21:('IQ3_S',256,110),28:('IQ2_S',256,82),23:('IQ4_XS',256,136),26:('I32',1,4),27:('I64',1,8)}
def header(p=P):
    f=open(p,'rb');b=f.read(64<<20);f.close();o=[8]
    def u(c):
        v=struct.unpack_from('<'+c,b,o[0])[0];o[0]+=struct.calcsize('<'+c);return v
    def s():
        n=u('Q');v=b[o[0]:o[0]+n];o[0]+=n;return v.decode('utf8','replace')
    F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def val(t):
        if t==8:return s()
        if t==9:
            e=u('I');n=u('Q');return [val(e) for _ in range(n)]
        return u(F[t])
    nt=u('Q');nk=u('Q');KV={}
    for _ in range(nk):
        k=s();v=val(u('I'))
        if not k.startswith('tokenizer'):KV[k]=v
    L=[]
    for _ in range(nt):
        n=s();d=[u('Q') for _ in range(u('I'))];t=u('I');L.append((n,d,t,u('Q')))
    al=KV.get('general.alignment',32);base=(o[0]+al-1)//al*al;T={}
    for n,d,t,off in L:
        nm,bl,by=TY.get(t,('T%d'%t,1,0));T[n]=(d,nm,base+off,int(np.prod(d))//bl*by)
    return KV,T
KV,T=header()
_fd=os.open(P,os.O_RDONLY|os.O_DIRECT)
def read(off,n):
    a=off&~4095;e=(off+n+4095)&~4095;m=mmap.mmap(-1,e-a);got=0
    while got<off+n-a:
        r=os.preadv(_fd,[memoryview(m)[got:]],a+got)
        if r<=0:break
        got+=r
    return np.frombuffer(m,np.uint8,n,off-a)
def rows(name,r0,nr):
    d,t,off,by=T[name];N=int(np.prod(d[1:]));rb=by//N
    return read(off+r0*rb,nr*rb).reshape(nr,rb)
def q8(name,r0,nr):
    b=rows(name,r0,nr).reshape(nr,-1,34)
    return b[:,:,:2].copy().view(np.uint16)[:,:,0],b[:,:,2:].view(np.int8)
