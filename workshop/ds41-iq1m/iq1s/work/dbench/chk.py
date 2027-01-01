import sys,re,numpy as np,torch
from pathlib import Path
sys.path.insert(0,'/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41')
import dspark_ref as ref
src=open('/srv/dev/projects/ds41-iq1m/draft/score_q.py').read()
g={'torch':torch,'bits':3}; exec(src[src.index('def q(x)'):src.index("w4=lambda")]+"w4=lambda x:b32(x,True,-7)\n",g)
ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')); P=np.memmap('/srv/ai/work/ds41-1214-dspark-q3/pack-0000.vjdata',np.uint8,'r')
T={l.split()[0]:list(map(int,l.split()[1:])) for l in open(sys.argv[1])}
def f16(w): return torch.from_numpy(w.astype(np.uint16).view(np.float16).astype(np.float32))
def dec(n):
    o,b,r,c,grp,fmt,_=T[n]; d=P[o:o+b]; N=r*c
    if grp==64:
        q=d[:N//32*12].view(np.uint32).reshape(-1,3); m=d[b-N//64*4:].view(np.uint32); k=np.arange(32); W=q[:,k//16]
        v=(W>>(4*((k%16)//2)+2*(k%2)))&3; v|=((q[:,[2]]>>(4*((k%16)//2)+2*(k//16)+k%2))&1)<<2
        v=torch.from_numpy(v.astype(np.float32)).reshape(-1,64); return ((v-f16(m>>16)[:,None])*f16(m&65535)[:,None]).reshape(r,c)
    q=d[:N//2].view(np.uint32); k=np.arange(8)*4; v=((q[:,None]>>k)&15).astype(np.int32); v=np.where(v>7,v-16,v)
    return (torch.from_numpy(v.astype(np.float32)).reshape(-1,32)*f16(d[N//2:N//2+N//16].view(np.uint16))[:,None]).reshape(r,c)
bad=0
for n in ('mtp.0.ffn.experts.0.w1.weight','mtp.1.ffn.experts.77.w2.weight','mtp.2.ffn.experts.127.w3.weight','mtp.0.attn.wq_b.weight','mtp.1.attn.wo_a.weight','mtp.2.attn.wo_b.weight','mtp.2.ffn.shared_experts.w2.weight'):
    a=dec(n); f=g['q'] if 'experts.' in n and 'shared' not in n else g['w4']; b=f(ck.get(n)); e=(a-b).abs().max().item(); same=(a==b).float().mean().item(); bad+=e!=0
    print('MEASURED',n,tuple(a.shape),T[n][4:],'max diff %.3g equal %.6f'%(e,same))
print('bad',bad)
