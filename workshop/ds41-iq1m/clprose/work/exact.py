"""exact.py FILE POS: layers 38 and 39 of a saved place in double precision, each stage from the step's own input, against the step; and three plain fp32
recomputations (orders of summation) as the yardstick. Rule (TRIALS.md, before the run): a stage is within its bound if error <= 4 x the largest of the three."""
import sys,struct,re,numpy as np
sys.path.insert(0,'/srv/dev/projects/flint-upstream-reference-59afbb/gguf-py')
from layer import saved; from ggufmap import table
import gguf.quants as GQ; from gguf.constants import GGMLQuantizationType as GT
PAT='/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf'; T=table(PAT); H=5120
def raw(n,a=0,z=None):
    f,t,sh,o=T[n]
    if z is None: z=GQ.quant_shape_to_byte_shape(tuple(reversed(sh)),GT(t)); z=int(np.prod(z))
    h=open(f,'rb'); h.seek(o+a); return np.frombuffer(h.read(z),np.uint8)
def q5k(b):
    b=b.reshape(-1,176); d=b[:,:4].copy().view(np.float16).astype(float); s=b[:,4:16].astype(int); lo=np.concatenate([s[:,:4]&63,(s[:,8:12]&15)|((s[:,:4]>>6)<<4)],1); mi=np.concatenate([s[:,4:8]&63,(s[:,8:12]>>4)|((s[:,4:8]>>6)<<4)],1)
    qh=np.unpackbits(b[:,16:48],axis=1,bitorder='little').reshape(-1,32,8); q=b[:,48:176].reshape(-1,4,32); hi=b[:,16:48]
    out=np.empty((len(b),8,32))
    for i in range(4): out[:,2*i]=(q[:,i]&15)+16*((hi>>(2*i))&1); out[:,2*i+1]=(q[:,i]>>4)+16*((hi>>(2*i+1))&1)
    return (out*(d[:,:1]*lo)[:,:,None]-(d[:,1:]*mi)[:,:,None])
def mat(n,e=None):
    f,t,sh,o=T[n]; r=tuple(reversed(sh)); a,z=0,None
    if e is not None: r=r[1:]; z=int(np.prod(GQ.quant_shape_to_byte_shape(r,GT(t)))); a=e*z
    b=raw(n,a,z)
    if t==0: return b.view(np.float32).astype(float).reshape(r)
    if t==13: return q5k(b).reshape(r)
    return GQ.dequantize(b.reshape(GQ.quant_shape_to_byte_shape(r,GT(t))),GT(t)).reshape(r) # stored as fp32, widened when used
def e4m3(b): e,m=(b>>3)&15,b&7; v=np.where(e==0,m*2.**-9,(1+m/8)*2.**(e-7.)); return np.where(b&128,-v,v)
def rows(ring,new,cmp_,pos):
    w=ring.reshape(128,528).copy(); w[pos%128]=new; w=w[[p%128 for p in range(max(0,pos-127),pos+1)]]; A=e4m3(w[:,:512].astype(int))*2.**(np.repeat(w[:,512:].astype(int),32,1)-127)
    c=cmp_.reshape(-1,288)[:pos+1]; n=np.empty((len(c),512),int); n[:,::2]=c[:,:256]&15; n[:,1::2]=c[:,:256]>>4; E=np.array([0,.5,1,1.5,2,3,4,6]); B=np.where(n&8,-1,1)*E[n&7]*e4m3(np.repeat(c[:,256:].astype(int),16,1)); return np.concatenate([A,B])
def freq():
    h=32; e=np.float32(2)*np.arange(h,dtype=np.float32)/np.float32(64); f=np.float32(1)/np.power(np.float32(160000),e); cd=lambda r:64*np.log(65536/(r*2*np.pi))/(2*np.log(160000.)); lo=max(int(np.floor(cd(32))),0); hi=min(int(np.ceil(cd(1))),63)
    ramp=np.clip((np.arange(h,dtype=np.float32)-np.float32(lo))/np.float32(max(hi-lo,1e-3)),0,1).astype(np.float32); s=np.float32(1)-ramp; return (f/np.float32(16)*(np.float32(1)-s)+f*s).astype(np.float32)
class M: # arithmetic: double, or fp32 with an order of the columns
    def __init__(s,ty,seed=None): s.t=ty; s.seed=seed
    def c(s,x): return np.asarray(x,s.t)
    def mul(s,W,x):
        W,x=s.c(W),s.c(x)
        if s.seed is None: return W@x
        p=np.arange(W.shape[1])[::-1] if s.seed==0 else np.random.default_rng(s.seed).permutation(W.shape[1]); return W[:,p]@x[p]
def norm(m,x,w): x=m.c(x); i=m.t(1)/np.sqrt(m.t((x.astype(float)**2).mean())+m.t(1e-20)); y=x*i; return y if w is None else y*m.c(w)
def rope(m,v,pos,sign):
    a=(np.float32(pos)*freq()).astype(float)*sign; c,s=m.c(np.cos(a)),m.c(np.sin(a)); v=v.copy(); t=v[...,448:].copy(); v[...,448::2]=t[...,::2]*c-t[...,1::2]*s; v[...,449::2]=t[...,::2]*s+t[...,1::2]*c; return v
def site(m,hc,L,k):
    g=lambda n:W(f'blk.{L}.hc_{k}_{n}.weight'); mix=m.mul(g('fn').reshape(24,4*H),norm(m,hc.ravel(),None)); sc,b=m.c(g('scale').ravel()),m.c(g('base').ravel()); sg=lambda z:1/(1+np.exp(-z)); eps=m.t(1e-6)
    pre=sg(mix[:4]*sc[0]+b[:4])+eps; post=2*sg(mix[4:8]*sc[1]+b[4:8]); c=(mix[8:]*sc[2]+b[8:]).reshape(4,4); c=np.exp(c-c.max(1,keepdims=True)); c=c/c.sum(1,keepdims=True)+eps
    for i in range(20):
        if i: c=c/(c.sum(1,keepdims=True)+eps)
        c=c/(c.sum(0,keepdims=True)+eps)
    return pre,post,c
def post(m,f,hc,p,c): return m.c(p)[:,None]*m.c(f)[None]+m.c(c).reshape(4,4).T@m.c(hc)
cache={}
def W(n,e=None): # keeps one layer only
    for k in [k for k in cache if k[0].split('.')[1]!=n.split('.')[1]]: del cache[k]
    if (n,e) not in cache: cache[n,e]=mat(n,e)
    return cache[n,e]
def attention(m,x,L,pos,kv):
    b=f'blk.{L}.attn_'; qa=norm(m,m.mul(W(b+'q_a.weight'),x),W(b+'q_a_norm.weight')); q=rope(m,m.mul(W(b+'q_b.weight'),qa).reshape(64,512),pos,1); K=m.c(kv); s=(q@K.T)*m.t(1/np.sqrt(512)); k=m.c(W(b+'sinks.weight')); mx=np.maximum(s.max(1),k)
    w=np.exp(s-mx[:,None]); o=(w@K)/(w.sum(1)+np.exp(k-mx))[:,None]; o=rope(m,o,pos,-1).reshape(8,4096); A=W(b+'output_a.weight').reshape(8,1024,4096); return m.mul(W(b+'output_b.weight'),np.concatenate([m.mul(A[i],o[i]) for i in range(8)]))
def clampmeta():
    from gguf import GGUFReader
    import glob; r=GGUFReader(sorted(glob.glob(PAT))[0]); return {k:[float(np.asarray(f.parts[i]).ravel()[0]) for i in f.data] for k,f in r.fields.items() if 'clamp' in k}
def swiglu(m,g,u,c):
    if c>0: g=np.minimum(g,m.t(c)); u=np.clip(u,-m.t(c),m.t(c))
    return g/(1+np.exp(-g))*u
def experts(m,x,L,ids,z,ce,cs):
    sp=np.sqrt(np.logaddexp(0,m.c(z[ids]))); w=sp/sp.sum()*m.t(1.5); y=m.c(np.zeros(H)); b=f'blk.{L}.ffn_'
    for i,e in enumerate(ids): y=y+m.mul(W(b+'down_exps.weight',int(e)),w[i]*swiglu(m,m.mul(W(b+'gate_exps.weight',int(e)),x),m.mul(W(b+'up_exps.weight',int(e)),x),ce))
    return y+m.mul(W(b+'down_shexp.weight'),swiglu(m,m.mul(W(b+'gate_shexp.weight'),x),m.mul(W(b+'up_shexp.weight'),x),cs))
rel=lambda a,b:np.linalg.norm(np.asarray(a,float).ravel()-np.asarray(b,float).ravel())/np.linalg.norm(np.asarray(b,float))
def main(f,pos):
    R=saved(f); v=lambda n:np.frombuffer(R[n],np.float32); cl=clampmeta(); print({k:x[38:40] for k,x in cl.items()}); ce=[x for k,x in cl.items() if 'shexp' not in k][0]; cs=[x for k,x in cl.items() if 'shexp' in k][0]
    D=M(np.float64); Y=[M(np.float32),M(np.float32,0),M(np.float32,7)]; bad=[]
    for L in (38,39):
        for who in ('fast','base','six'):
            for part in ('step','reference'):
                g=lambda s,l=L:v(f'{who} {part} {l} {s}'); fp,ft=g(1,L-1),g(1); kv=rows(np.frombuffer(R[f'ring before {L}'],np.uint8),np.frombuffer(R[f'{who} stored row {L}'],np.uint8),np.frombuffer(R[who+' compressed rows of 20'],np.uint8),pos)
                def block(m,s):
                    if s=='A':
                        hc=post(D,g(6,L-1),g(4,L-1).reshape(4,H),fp[28:32],fp[32:48]); hc=m.c(hc); _,p,c=site(m,hc,L,'attn'); x=norm(m,m.c(fp[24:28])@hc,W(f'blk.{L}.attn_norm.weight')); return post(m,attention(m,x,L,pos,kv),hc,p,c)
                    if s=='B': return norm(m,m.c(ft[:4])@m.c(g(4).reshape(4,H)),W(f'blk.{L}.ffn_norm.weight'))
                    if s=='C': return m.mul(W(f'blk.{L}.ffn_gate_inp.weight'),g(5))
                    return experts(m,g(5),L,np.frombuffer(R[f'{who} {part} experts {L}'],np.uint32),v(f'{who} {part} scores {L}').astype(float),ce[L],cs[L])
                line=f'{who:4} {part:9} layer {L}:'
                for s,n,have in (('A','streams after attention',g(4)),('B','expert input',g(5)),('C','router scores',v(f'{who} {part} scores {L}')),('D','expert output',g(6))):
                    e=block(D,s); err=rel(have,e); y=max(rel(block(m,s),e) for m in Y); ok=err<=4*y; line+=f' | {n} {err:.2e} (fp32 {y:.2e}){"" if ok else " OUTSIDE"}'; ok or bad.append((who,part,L,n,round(err/y,1)))
                print(line,flush=True)
    print('OUTSIDE:',bad or 'none')
if __name__=='__main__': main(sys.argv[1],int(sys.argv[2]))
