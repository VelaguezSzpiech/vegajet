"""Verdict from states of the target at layers 37, 38, 39 (taps) and at the end (h): does the output head on that state already name the next word?
If layer 37 of 40 is poor, a middle layer is worse and dropping rows in the middle is dead. Rows of the recorded greedy text."""
import sys,struct,numpy as np,torch
from pathlib import Path
R=Path('/srv/dev/projects/ds41-iq1m'); O=Path('/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41')
sys.path[:0]=[str(R/'iq1s/src/tools'),str(O)]
from ram_t1_weights import Weights
import dspark_ref as ref
torch.set_num_threads(4); torch.set_grad_enabled(False)
W=Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s',str(R/'iq1s/work/cpu/decode.so'))
from ceil import T,PROSE,CODE
nw=torch.from_numpy(np.asarray(W.read('output_norm.weight'))).float().flatten()
X=[];Y=[];D=[];G=[]
for n,t in T.items():
    b=open(R/f'iq1s/work/caps/{n}.cap','rb').read(); N,_=struct.unpack('<2I',b[:8]); o=8+8*N+4*N*3*512
    h=np.frombuffer(b,'<f4',N*5120,o).reshape(N,1,5120); o+=4*N*5120+4*N*3*512+4*N*512; tp=np.frombuffer(b,'<f4',N*3*5120,o).reshape(N,3,5120)
    a=t['a']; X.append(torch.from_numpy(np.concatenate([tp[a],h[a]],1).copy())); Y.append(t['ids'][a+1]); D.append(t['lin_id'][:,0,0]); G+=[n]*len(a)
X=torch.cat(X); Y=torch.from_numpy(np.concatenate(Y)).long(); D=torch.from_numpy(np.concatenate(D)).long(); G=np.array(G)
S=[('norm',ref.rms(X.view(-1,5120),nw,1e-20)),('as is',X.reshape(-1,5120))]; best={k:[torch.full((len(x),),-1e9),torch.zeros(len(x)).long()] for k,x in S}
for i in range(0,129280,2048):
    m=min(2048,129280-i); w=W.read('output.weight',i,m).T
    for k,x in S:
        v,j=(x@w).max(1); u=v>best[k][0]; best[k][0][u]=v[u]; best[k][1][u]=j[u]+i
for k,_ in S:
    p=best[k][1].view(-1,4)
    for g,L in (('prose',PROSE),('code',CODE)):
        q=torch.from_numpy(np.isin(G,L)); ok=D==Y
        print(k,g,'names the next word at taps 37 38 39, end:',[round(float((p[q,z]==Y[q]).float().mean()),3) for z in range(4)],'| says draft word is wrong when it is wrong:',[round(float((p[q&~ok,z]!=D[q&~ok]).float().mean()),3) for z in range(4)],'when it is right:',[round(float((p[q&ok,z]!=D[q&ok]).float().mean()),3) for z in range(4)])
