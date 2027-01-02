"""gaps.py : for every recorded place and draft slot of the 10 prose texts: how far (logits) the draft word lies under the main model's best word, on the recorded text (valid where the slots before were right). CPU, reads output.weight only. Writes gaps.bin (per text of sim_texts.bin: n*5 float) and second.npz."""
import sys,struct; from pathlib import Path; import numpy as np, torch, torch.nn.functional as F
sys.dont_write_bytecode=True
R='/srv/dev/projects/ds41-iq1m/'; sys.path.insert(0,R+'iq1s/src/tools'); from ram_t1_weights import Weights
torch.set_num_threads(8); torch.set_grad_enabled(False); W=Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s',R+'iq1s/work/cpu/decode.so')
f=open(R+'clrace3/work/sim_texts.bin','rb'); n,=struct.unpack('i',f.read(4)); T=[]
for _ in range(n):
    nm=f.read(16).split(b'\0')[0].decode(); h=struct.unpack('2i',f.read(8)); rd=lambda c,t:np.frombuffer(f.read(4*c),t)
    ids=rd(h[0],'i4'); a=rd(h[1],'i4'); d=rd(h[1]*5,'i4').reshape(-1,5); c=rd(h[1]*5,'f4').reshape(-1,5); m=rd(h[1]*5,'f4').reshape(-1,5); T.append((nm,ids,a,d,c,m))
z=np.load(R+'clprose/work/cache/all16.npz'); O=torch.cat([W.read('output.weight',i,min(16384,129280-i)) for i in range(0,129280,16384)]); out=open('gaps.bin','wb'); S={}
for nm,ids,a,d,c,m in T:
    b=(Path(R)/f'iq1s/work/caps/{nm}.cap').read_bytes(); N,p=struct.unpack('<2I',b[:8]); cid=np.frombuffer(b,'i4',N,8); top=np.frombuffer(b,'i4',N,8+4*N); H=torch.from_numpy(np.frombuffer(b,'f4',N*5120,8+8*N+4*N*1536).reshape(N,5120).copy())
    L=F.linear(H,O); best=L.max(1)[0]; assert (L.argmax(1).numpy()==top).all(); assert (cid[:len(ids)]==ids[:N]).all(), nm
    g=np.full(d.shape,np.nan,'f4')
    for j in range(5):
        r=a+j; ok=r<N; g[ok,j]=(best[r[ok]]-L[torch.from_numpy(r[ok].astype('i8')),torch.from_numpy(d[ok,j].astype('i8'))]).numpy()
    truth=np.stack([ids[np.minimum(a+1+j,len(ids)-1)] for j in range(5)],1); same=(d==z[nm+'/lin_id'][:,:,0]).mean()
    right=d==truth; print(f"{nm:9s} rows {N} ids {len(ids)} places {len(a)}; draft equals all16 {same:.3f}; right words with gap 0: {(g[right]==0).mean():.3f}, wrong with gap 0: {(g[~right]==0).mean():.3f}, missing {np.isnan(g).sum()}")
    g.tofile(out); S[nm+'/r0']=z[nm+'/r0_id']; S[nm+'/p']=np.exp(z[nm+'/r0_val']-z[nm+'/r0_lse'][:,None]); S[nm+'/t']=truth; S[nm+'/g']=g; S[nm+'/d']=d; S[nm+'/c']=c
np.savez('second.npz',**S)
P=[k[:-3] for k in S if k.endswith('/r0') and k.startswith('prose')]; pre=lambda n,j:np.all(S[n+'/d'][:,:j]==S[n+'/t'][:,:j],1)
for m in(0,.15,.5,1.):
    print(f'margin {m}: share accepted given the slots before exactly right:',[round(float(np.mean(np.concatenate([(S[n+"/d"][pre(n,j),j]==S[n+"/t"][pre(n,j),j])|(S[n+"/g"][pre(n,j),j]<=m) for n in P]))),3) for j in range(5)])
