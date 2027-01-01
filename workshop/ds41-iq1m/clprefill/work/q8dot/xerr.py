"""Error of one 8-bit scale per 32 inputs on REAL inputs (dump of iq_tile_prefill, VJ_IQ_XDUMP) and the weights of the same layer, card 0's part.
xerr.py DUMP | --names   Prints per layer and shape: relL2 of input and product (rows 0-15, first tokens, and 320-335), the worst token, and the largest input over the rms of its row."""
import sys,struct,mmap,glob,collections
import numpy as np
F=sorted(glob.glob('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf'));T={}
def head(f):
    fh=open(f,'rb');m=mmap.mmap(fh.fileno(),0,prot=mmap.PROT_READ);p=0
    def u(c):
        nonlocal p;v=struct.unpack_from('<'+c,m,p)[0];p+=struct.calcsize(c);return v
    def s():
        nonlocal p;n=u('Q');v=m[p:p+n];p+=n;return v.decode()
    S={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def val(t):
        nonlocal p
        if t==8: return s()
        if t==9:
            e=u('I');n=u('Q')
            if e in S: p+=n*struct.calcsize(S[e]);return None
            for _ in range(n): val(e)
            return None
        return u(S[t])
    assert m[:4]==b'GGUF';p=8;nt=u('Q');nk=u('Q');al=32
    for _ in range(nk):
        k=s();v=val(u('I'))
        if k=='general.alignment': al=v
    r=[]
    for _ in range(nt):
        n=s();d=[u('Q') for _ in range(u('I'))];r.append((n,d,u('I'),u('Q')))
    base=(p+al-1)//al*al
    for n,d,t,o in r: T[n]=(m,base+o,d,t)
for f in F: head(f)
if sys.argv[1]=='--names':
    for n,(m,o,d,t) in T.items():
        if n.startswith(('blk.3.',)) and 'exps' not in n: print(n,d,t)
    sys.exit()
def q5(name,rows,cols):
    """First `cols` inputs of rows 0..rows-1 as q (int), s, m per 32 inputs."""
    m,o,d,t=T[name];assert t==13,(name,t);stride=d[0]//256*176;b=np.stack([np.frombuffer(m,np.uint8,cols//256*176,o+i*stride) for i in range(rows)]).reshape(-1,176)
    # file order: d, dmin, 12 bytes of scales, 32 high bits, 128 nibbles; six bits per scale as ggml stores them for K-quants
    dd=b[:,0:4].copy().view(np.float16).astype(np.float64);u=b[:,4:16].copy().view(np.uint32);u0,u1,u2=u.T;k1,k2,k3=0x3f3f3f3f,0x0f0f0f0f,0x03030303
    m1=((u2>>4)&k2)|(((u1>>6)&k3)<<4);m0=u1&k1;s1=(u2&k2)|(((u0>>6)&k3)<<4);s0=u0&k1
    sc=np.stack([s0,s1],1).astype(np.uint32).copy().view(np.uint8);mn=np.stack([m0,m1],1).astype(np.uint32).copy().view(np.uint8);q=np.zeros((len(b),8,32))
    for j in range(8): q[:,j]=((b[:,48+32*(j//2):80+32*(j//2)]>>(4*(j&1)))&15)|(((b[:,16:48]>>j)&1)<<4)
    w=dd[:,0,None,None]*sc[:,:,None]*q-dd[:,1,None,None]*mn[:,:,None];return w.reshape(rows,cols)
X=collections.defaultdict(dict);raw=open(sys.argv[1],'rb').read();p=0
while p<len(raw):
    l,nc,row,_=struct.unpack_from('<4I',raw,p);p+=16;X[l,nc][row]=np.frombuffer(raw,np.float32,nc,p).astype(np.float64);p+=4*nc
N={1280:('attn_q_b',1024),4096:('attn_output_a',512),3072:('attn_output_b',1024),5120:('ffn_gate_shexp',1024),1024:('ffn_down_shexp',1024)}
print('layer cols | rows 0-15: input, product, worst token | rows 320-335: input, product, worst token | largest input / rms of its row')
for (l,nc),R in sorted(X.items()):
    n=[k for k in T if k.startswith(f'blk.{l}.{N[nc][0]}.')];assert len(n)==1,(l,nc,n);W=q5(n[0],N[nc][1],nc);out=[]
    for a in(0,320):
        x=np.stack([R[a+i] for i in range(16)]);g=x.reshape(16,-1,32);c=abs(g).max(-1,keepdims=True)/127;c[c==0]=1;xq=(np.rint(g/c)*c).reshape(16,nc);y=x@W.T;e=(xq-x)@W.T
        rel=np.sqrt((e**2).sum(1)/(y**2).sum(1).clip(1e-300));out+=[np.sqrt(((xq-x)**2).sum()/(x**2).sum()),np.sqrt((e**2).sum()/(y**2).sum()),rel.max(),(abs(x).max(1)/np.sqrt((x**2).mean(1)).clip(1e-300)).max()]
    print('%4d  %4d | %.4f %.4f %.4f | %.4f %.4f %.4f | %.0f, %.0f'%(l,nc,*out[:3],*out[4:7],out[3],out[7]))
