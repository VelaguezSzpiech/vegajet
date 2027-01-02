import sys,json,os,time
import numpy as np
B='/srv/dev-bulk/builds/m5n/'; sys.path.insert(0,B+'neonmtp/src/tools/m5n')
import m5n_oracle as mo
from m5n_gguf import GgufCheckpoint
import glob
F=np.float32
m=mo.Model(GgufCheckpoint(glob.glob('/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf')[0]),cache_gb=6.0,taps=False)
W=np.memmap(B+'final4/work/nll/W.f32',F,'r').reshape(-1,3072)
ids={}
for l in open(B+'final4/work/nll.jsonl'):
    d=json.loads(l); ids[d['id']]=d['ids']
T=[('notes',B+'final4/work/nll/notes_c1.f32',ids['notes_c1']),('learn',B+'final4/work/nll/learn_c1.f32',ids['learn_c1']),('doc',B+'final4/work/nll/doc_c1.f32',ids['doc_c1']),('long',B+'final4/work/nll2/long_c4.f32',ids['long_c4'][:1500])]
def top(H):  # top-1 and log-prob table is too big: ids only
    best=np.full(len(H),-1e30,F); at=np.zeros(len(H),int)
    for a in range(0,len(W),32768):
        s=H@W[a:a+32768].T; j=s.argmax(1); v=s[np.arange(len(H)),j]; k=v>best; best[k]=v[k]; at[k]=a+j[k]
    return at
nw=m.w('norm.weight'); pre='mtp_layers.0.'
def mtp(tok,h,int8=0,swap=0,prenorm=0,short='x',onorm='mtp_norm.weight',window=0):
    m.int8_act=bool(int8); eps=m.eps
    if prenorm: h=h/nw
    e=mo.rms(m.c.rows('tok_embeddings.weight',list(tok)),m.w('mtp_norm_e.weight'),eps); hh=mo.rms(h,m.w('mtp_norm_h.weight'),eps)
    eh=np.concatenate([hh,e] if swap else [e,hh],1); x=(mo.q8_gemv(eh) if int8 else eh)@m.w('mtp_linear.weight').T
    r=x+m.mqa(pre,mo.rms(x,m.w(pre+'attention_norm.weight'),eps),{},m.p['mtp']['dsa'],pre+'attention.',lambda *a:None)
    s=mo.rms({'x':x,'r':r}[short],m.w(pre+'shortcut_moe_pre_norm.weight'),eps)
    r=r+m.moe_ffn(pre,mo.rms(r,m.w(pre+'ffn_norm.weight'),eps),s,lambda *a:None)
    return mo.rms(r,m.w(onorm),eps)
V={'ours, exact':{},'ours, 8-bit':dict(int8=1),'state before norm':dict(prenorm=1),'swapped inputs':dict(swap=1),'shortcut after attention':dict(short='r'),'main output norm':dict(onorm='norm.weight')}
if __name__=='__main__':
    for n,f,t in T:
        H=np.fromfile(f,F).reshape(-1,3072)[:len(t)]; t=np.array(t[:len(H)]); tr=top(H); z=np.concatenate([np.zeros((1,3072),F),H[:-1]])
        for v,k in V.items():
            t0=time.time(); g=top(mtp(t,z,**k)); print(f'{n:6s} {v:26s} same as model {np.mean(g[1:]==tr[1:]):.3f}  next word {np.mean(g[1:-1]==t[2:]):.3f} (model {np.mean(tr[1:-1]==t[2:]):.3f})  {time.time()-t0:.0f}s',flush=True)
