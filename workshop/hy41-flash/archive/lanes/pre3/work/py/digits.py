# How many 8-bit digits does a tile (32 columns x 32 tokens) need, if every tile may add the same absolute error? Real activations, real weights.
import sys; sys.path[:0]=['/srv/dev/projects/hy41-flash/pre3/work/py','/srv/dev/projects/hy41-flash/prefill/work/tools']
import numpy as np, hyg, real_quant_study as R
off,T=R.parse_gguf_index(R.GGUF)
D=[hyg.index(f'/srv/dev-bulk/builds/hy41/ref/golden/exact/{c}.hyg') for c in ('en','de','code','tool','long')]
def acts(n,l,sub=None):
    a=[]
    for m,r in D:
        for k in sorted(r):
            if k[0]==n and k[1]==l and k[2]>=1:
                v=hyg.get(m,r[k]); a.append(v if sub is None else v[sub])
    return np.array(a)
def wq8(name,rows=256):
    q,s=R.read_q8_rows(R.GGUF,off,T[name],min(rows,T[name][0][1])); return (q*s[:,:,None]).astype(np.float32)
MAT=[('q_a','attn_norm','blk.%d.attn_q_a.weight',4.92),('kv_a','attn_norm','blk.%d.attn_kv_a_mqa.weight',0),('gate','attn_norm','blk.%d.attn_gate.weight',50.3),
 ('q_b','q_resid','blk.%d.attn_q_b.weight',16.8),('out','attn_gated','blk.%d.attn_output.weight',50.3),
 ('rdown','ffn_norm','blk.%d.ffn_routed_down.weight',4.7),('shgate','ffn_norm','blk.%d.ffn_gate_shexp.weight',9.4),('rup','ffn_moe_out','blk.%d.ffn_routed_up.weight',4.7)]
if len(sys.argv)>1: print([ (k,v) for k,v in T.items() if k.startswith('blk.2.')]); sys.exit()
for l in (1,2,7,14,22,30,38,41):
    for n,a,wn,_ in MAT:
        w=wn%l
        if w not in T: print('no',w); continue
        W=wq8(w); X=acts(a,l).astype(np.float64); nt=X.shape[0]
        Xt=X.reshape(nt,-1,32); y=np.einsum('rbk,tbk->tr',W.astype(np.float64),Xt); yr=np.sqrt((y**2).mean(1))  # per token
        cw=np.sqrt((W.astype(np.float64)**2).mean((0,2)))                                                          # rms weight per block
        m=np.abs(Xt).max(2)                                                                                       # [t][b]
        nb=m.shape[1]
        rel=m*cw[None]*np.sqrt(32/3.)/yr[:,None]                       # error of a digit cut at 2^-B: rel * 2^-B, per block
        out=[]
        for tgt in (1.5e-7,5e-7):
            tau=tgt/np.sqrt(nb); bits=np.ceil(np.log2(np.maximum(rel/tau,1e-9)))+1-1   # value bits + sign - rounding half
            tb=bits.max(0); tk=bits
            out.append(' '.join(f'{(tb<=8*k).mean():.2f}' for k in (1,2,2.5,3))+f' avg {tb.mean():.1f} tok {tk.mean():.1f}')
        print(f'nt {nt} L{l:2d} {n:7s} nb {nb:3d} peak/rms {np.abs(Xt).max()/np.sqrt((Xt**2).mean()):6.1f} | 1.5e-7: tiles <=8,16,20,24 bits {out[0]} | 5e-7: {out[1]}',flush=True)
