"""Free drafting on the CPU from measured body outputs: per anchor 5 ids, 5 confidences, accepted count. conf.json"""
import sys,runpy,json,numpy as np,torch,torch.nn.functional as F
from pathlib import Path
R='/srv/dev/projects/ds41-iq1m/'; sys.path[:0]=[R,'/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41']
sys.argv=['score.py','dspark']; g=runpy.run_path(R+'draft/score.py',run_name='lib'); import dspark_ref as ref
torch.set_num_threads(6)
ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')); G=lambda n:ck.get('mtp.2.'+n)
nw,me,mh,cw=G('norm.weight'),G('markov_head.embed.weight'),G('markov_head.head.weight'),G('confidence_head.proj.weight')
out={}
for name,adir,xdir in (('code1','iq1s/work/dbench/in_code1','hits_code1'),('prose1','iq1s/work/dbench/in_prose1','hits_prose1'),('code1t','dspark/work/mkin_code1t','hits_th_code1'),('prose1t','dspark/work/mkin_prose1t','hits_th_prose1')):
    f=R+'dspark/work/'+xdir+'/x_new.bin'
    if not Path(f).exists(): print('no',f); continue
    n,p,d=g['cap'](R+f'iq1s/work/caps/{name}.cap'); a=torch.from_numpy(np.fromfile(R+adir+'/anchor.bin',np.int32)).long()
    raw=torch.from_numpy(np.fromfile(f,np.float32)).view(-1,5120); x=ref.rms(raw,nw,1e-20)
    base=torch.empty(len(x),129280)
    for i in range(0,129280,8192): m=min(8192,129280-i); base[:,i:i+m]=F.linear(x,g['W'].read('output.weight',i,m))
    base=base.view(-1,5,129280); x=raw.view(-1,5,5120); prev=d['ids'][a].long(); ids=[];conf=[] # confidence reads the row before the last norm
    for j in range(5):
        e=me[prev].float(); conf.append(torch.sigmoid(torch.cat([x[:,j],e],-1)@cw.float().T).flatten()); prev=(base[:,j]+<email>().T).argmax(-1); ids.append(prev)
    ids=torch.stack(ids,1); conf=torch.stack(conf,1); ok=(ids==d['ids'][a[:,None]+torch.arange(1,6)]).long().cumprod(1)
    out[name]=dict(conf=conf.tolist(),acc=ok.sum(1).tolist(),anchor=a.tolist(),ids=ids.tolist())
    print('MEASURED',name,'tok/step %.3f'%(1+ok.sum(1).float().mean()),'mean conf',[round(v,2) for v in conf.mean(0).tolist()],'hit',[round(v,2) for v in ok.float().mean(0).tolist()],flush=True)
json.dump(out,open('conf.json','w'))
