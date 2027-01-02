# hybrid.py : DSpark alone vs DSpark with a suffix-match override, on the texts whose DSpark CPU drafts (k3 rounding) are recorded in draft-texts/runs/base. CPU only, offline.
import sys,glob,os,struct
import numpy as np
sys.path.insert(0,'/srv/dev/opt/venvs/ds41-ref/lib/python3.12/site-packages')
import torch
D='/srv/dev-bulk/datasets/draft-texts/'
MS={1:14.72,2:20.70,3:24.25,4:28.43,5:32.70,6:37.30}
tot={}
for f in sorted(glob.glob(D+'runs/base/*.pt')):
    name=os.path.basename(f)[:-3]; rec=D+'rec/'+name+'.drec'
    if not os.path.exists(rec): continue
    b=open(rec,'rb').read(48+4*1100000); r,w=struct.unpack('<2I',b[8:16]); ids=np.frombuffer(b,'<i4',r+w,40).tolist()
    g=torch.load(f)[...,0].numpy()           # [places, 5]: draft words at place p = r+i
    n=len(g)
    out={}
    for mode in ('dspark','suffix overrides, match>=8','suffix overrides, match>=5','suffix overrides, match>=3','best of both per step (oracle)'):
        idx={}; done=0; NMAX=16; p=r+1; steps=0; words=0
        while p<=r+n:
            while done<p-1:
                for k in range(3,NMAX+1):
                    if done-k+1>=0: idx[tuple(ids[done-k+1:done+1])]=done
                done+=1
            ds=g[p-1-r].tolist(); suf=None   # the draft made at the last known word, place p-1, predicts words p .. p+4
            for k in range(NMAX,2,-1):
                j=idx.get(tuple(ids[p-k:p]))
                if j is not None: suf=(k,ids[j+1:j+6]); break
            def run(prop):
                a=0
                while a<len(prop) and p+a<len(ids)-1 and ids[p+a]==prop[a]: a+=1
                return a
            if mode=='dspark': a=run(ds)
            elif mode.startswith('best'): a=max(run(ds),run(suf[1]) if suf else 0)
            else:
                m=int(mode.split('>=')[1]); a=run(suf[1]) if suf and suf[0]>=m and len(suf[1])==5 else run(ds)
            p+=a+1; steps+=1; words+=a+1
        out[mode]=words/steps
    print('%-9s places %4d  '%(name,n)+'  '.join('%s: %.3f'%(k,v) for k,v in out.items()))
    for k,v in out.items(): tot.setdefault(k,[]).append(v)
print('mean words a step:',{k:round(sum(v)/len(v),3) for k,v in tot.items()})
