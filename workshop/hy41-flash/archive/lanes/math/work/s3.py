# scales: are they fp16(bf16/127)? how many bits per record / tile?
import gg,numpy as np
# table: every bf16 max value -> fp16(d) with d=float32(amax*(1/127)) as ggml does (d=max/127; stored fp16)
B=np.arange(0x3000,0x4400,dtype=np.uint32);v=(B<<16).view(np.float32);d=(v/np.float32(127)).astype(np.float16).view(np.uint16)
ok=set(d.tolist());print('map injective over range:',len(np.unique(d[d>0x0400])),(d>0x0400).sum())
inv={int(x):int(b) for b,x in zip(B,d)}
for c in ('attn_gate','attn_output','attn_q_b','attn_v_b','attn_k_b','attn_q_a','ffn_routed_down','ffn_routed_up','ffn_down_shexp','ffn_up_shexp','ffn_gate_shexp','engram_kv'):
  for l in ((1,11,31) if c=='engram_kv' else (0 if c.startswith('attn') else 2,18,41)):
    n='blk.%d.%s.weight'%(l,c);R=int(np.prod(gg.T[n][0][1:]));nr=min(R//64*64,1024);s,_=gg.q8(n,(R-nr)//2//64*64,nr)
    u,ix=np.unique(s,return_inverse=True);hit=np.array([int(x) in inv for x in u]);b=np.array([inv.get(int(x),0) for x in u])[ix].reshape(s.shape)
    sub=(s<0x400).mean()
    rec=b[:, :s.shape[1]//2*2].reshape(nr//64,64,-1,2).transpose(0,2,1,3).reshape(-1,128)
    f=lambda k:((rec.max(1)-rec.min(1))<k).mean()
    til=b.reshape(nr//64,-1);med=np.sort(til,1);base=np.array([max(m[-1]-255,0) for m in med])[:,None]
    print('%-28s from-bf16 %.4f of blocks  denormal %.4f | record range<128 %.3f <256 %.4f <512 %.5f | tile base=max-255: exceptions %.5f'%(n,hit[ix].mean(),sub,f(128),f(256),f(512),(til<base).mean()))
