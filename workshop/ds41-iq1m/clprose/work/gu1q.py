"""gu1q.py: compiled one-row Q1_0 gate/up kernels (newer row1, older m6) in the simulator against a double-precision sum, real weights.
The kernel gives only SwiGLU(gate, up), so the error of an output is set against 2^-24 x sum of absolute terms of both sums, carried through SwiGLU."""
import sys,struct,numpy as np
sys.path.insert(0,'/srv/dev/projects/irongate/sim'); import card,isa
from ggufmap import table
W='/srv/dev/projects/ds41-iq1m/clprose/work/'; MD='/srv/dev/projects/ds41-iq1m/accept/work/mods/m13_staging/'; print('simulator',card.version())
T=table('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf')
def raw(n,a,z): f,t,sh,o=T[n]; h=open(f,'rb'); h.seek(o+a); return np.frombuffer(h.read(z),np.uint8).copy()
def saved(f):
    d=open(f,'rb').read(); o=0; R={}
    while o<len(d): z=struct.unpack_from('<Q',d,o+40)[0]; R[d[o:o+40].rstrip(b'\0').decode()]=d[o+48:o+48+z]; o+=48+z
    return R
S=np.frombuffer(saved(W+'survey/s5.layer39.code1.40')['one reference 0'],np.float32).astype(float)
Lx=35; N=raw(f'blk.{Lx}.ffn_norm.weight',0,20480).view(np.float32).astype(float); x=(S/np.sqrt((S*S).mean())*N).astype(np.float32)
print('activations: saved mean stream into layer 37 of code1 40, normed with layer 35 weights (realistic, not the real ones); largest/rms %.1f'%(np.abs(x).max()/np.sqrt((x.astype(float)**2).mean())))
src=open(W+'survey.py').read(); exec('import struct,numpy as np\ndef read'+src.split('def read')[1].split('\nsg=lambda')[0])
E=read(W+'survey/s5.code1')[40,Lx,0][1]; ids=list(E)+[i for i in np.random.default_rng(1).permutation(384) if i not in E][:24]; print('experts of the place',list(E))
RB=5120//128*18; I=768
def weights(b):
    b=b.reshape(I,40,18); d=b[:,:,:2].copy().view(np.float16)[:,:,0].astype(float); s=np.unpackbits(b[:,:,2:],axis=2,bitorder='little').astype(float)*2-1; return d[:,:,None]*s
rows=[]
import os
new,old=isa.Code(MD+'vj_ds41_iq1m_gu_row1_m6_f32_q1_0.hsaco'),isa.Code(MD+'vj_ds41_iq1m_gu_m6_f32_q1_0.hsaco')
def run(code,name,grid,block,g,u,x):
    A=[0x100000000000+k*0x100000000 for k in range(5)]; task=struct.pack('<QQQIHH8s6f',A[1],A[2],0,I,1,0,bytes(8),1,0,0,0,0,0)
    out=np.zeros(4096,np.uint8); seg=[(A[0],np.frombuffer(task.ljust(4096,b'\0'),np.uint8).copy()),(A[1],np.concatenate([g,np.zeros(4096,np.uint8)])),(A[2],np.concatenate([u,np.zeros(4096,np.uint8)])),(A[3],x.view(np.uint8).copy()),(A[4],out)]
    ka=struct.pack('<QQQIIIIfI',A[0],A[3],A[4],5120,1,5120,1024,0.,0x49514D36); card.launch(code,name,ka,grid,block,seg,threads=2,timed=False,dry=False); return out.view(np.float32)[:I].copy()
u24=2.**-24
for e in ids:
    z=2304*RB; off=e*z; g,u=(raw(f'blk.{Lx}.ffn_{k}_exps.weight',off,I*RB) for k in ('gate','up')); wg,wu=weights(g),weights(u); X=x.astype(float).reshape(40,128)
    G=(wg*X).sum((1,2)); U=(wu*X).sum((1,2)); SG,SU=(np.abs(wg*X)).sum((1,2)),(np.abs(wu*X)).sum((1,2))
    sig=1/(1+np.exp(-G)); Y=G*sig*U; # sensitivity of the output to both sums, in units of 2^-24 x sum of absolute terms
    unit=u24*(np.abs(sig*(1+G*(1-sig))*U)*SG+np.abs(G*sig)*SU)
    rows.append([(run(new,'vj_ds41_iq1m_gu_row1_m6_f32_q1_0',(1024*16,1,1),(1024,1,1),g,u,x)-Y)/unit,(run(old,'vj_ds41_iq1m_gu_m6_f32_q1_0',(256*24,1,1),(256,1,1),g,u,x)-Y)/unit]); print("expert",e,"max units new %.2f old %.2f"%tuple(np.abs(v).max() for v in rows[-1]),flush=True)
R=np.array(rows)
for s,sl in (('experts of the place',slice(0,6)),('24 others',slice(6,None))):
    for k,n in enumerate(('newer row1','older m6  ')):
        r=R[sl,k].ravel(); print(s,n,'outputs',r.size,'error in units: mean abs %.3f max %.2f signed mean %+.4f (standard error %.4f)'%(np.abs(r).mean(),np.abs(r).max(),r.mean(),r.std()/np.sqrt(r.size)))
