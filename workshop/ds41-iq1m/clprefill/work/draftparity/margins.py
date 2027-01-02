"""Margin (best minus second word) of single draft words. LIVE: printed by the card (drafttrace1, proven text). BODY: card rows of the one-card run on the CPU's own input rows, exact head on the CPU. Both against the CPU with original weights, only words whose followed prefix is the text."""
import re,sys,runpy,io,contextlib,numpy as np,torch; from pathlib import Path
R='/srv/dev/projects/ds41-iq1m/'
with contextlib.redirect_stdout(io.StringIO()): l=runpy.run_path('live.py',run_name='lib')
T=l['T']; same=l['same']; tr=l['tr']
sys.argv=['score.py','dspark']; g=runpy.run_path(R+'draft/score.py',run_name='lib'); import dspark_ref as ref; F=torch.nn.functional; W=g['W']
ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')); nw=ck.get('mtp.2.norm.weight'); me=ck.get('mtp.2.markov_head.embed.weight'); mh=ck.get('mtp.2.markov_head.head.weight')
def top2(x,e):
    v=torch.full((len(x),2),-1e30); k=torch.zeros(len(x),2,dtype=torch.long)
    for i in range(0,129280,8192):
        m=min(8192,129280-i); y=F.linear(x,W.read('output.weight',i,m))+e@mh[i:i+m].T; a,b=y.topk(2,-1); a=torch.cat([v,a],1); b=torch.cat([k,b+i],1); v,j=a.topk(2,-1); k=b.gather(1,j)
    return v,k
def show(name,rows): # word same, margin a, margin cpu
    e=np.array([r[1]-r[2] for r in rows if r[0]]); print(f'{name:46} words {len(rows):4}, equal {np.mean([r[0] for r in rows]):.3f}, margin difference where equal: median |d| {np.median(np.abs(e)):.3f}, 90 % {np.quantile(np.abs(e),.9):.3f}, mean {e.mean():+.3f} +- {e.std()/len(e)**.5:.3f}',flush=True)
rows=[]; s=open(R+'clrace3/work/cards/drafttrace1.log',errors='replace').read(); M={}
for m in re.finditer(r'SPEC DRAFT pos=(\d+) \S+ ids=([\d,]+) margins=([\d.,-]+)',s): M.setdefault((int(m[1]),m[2]),list(map(float,m[3].split(','))))
for n,k,d in l['out']:
    t=T[n]; c=t['lin_id'][k,:,0]; cm=t['lin_val'][k,:,0]-t['lin_val'][k,:,1]; q=M[(k+int(t['a'][0]),','.join(map(str,d)))]; h=same(c,tr(n,k)); rows+=[(d[j]==c[j],q[j],float(cm[j])) for j in range(min(h+1,5)) if j==0 or list(d[:j])==list(c[:j])]
show('LIVE card / CPU original',rows)
for n,h,i in (('prose1','hits_prose1','iq1s/work/dbench/in_prose1'),('prose1t','hits_th_prose1','dspark/work/mkin_prose1t')):
    _,p,d=g['cap'](R+f'iq1s/work/caps/{n}.cap'); a=torch.from_numpy(np.fromfile(R+i+'/anchor.bin','i4')).long(); pos=a[:,None]+torch.arange(5); e=me[d['ids'][pos].flatten().long()]; f=lambda x:top2(ref.rms(x.reshape(-1,5120),nw,1e-20),e)
    x=torch.from_numpy(np.fromfile(R+f'dspark/work/{h}/x_new.bin','f4')); v,w=f(x); v=v.view(-1,5,2).numpy(); w=w.view(-1,5,2).numpy(); raw=torch.from_numpy(np.load(R+f'accept/work/cache/{n}_xraw.npy')).float().view(-1,5,5120)[a-p]; vo,wo=f(raw); vo=vo.view(-1,5,2).numpy(); wo=wo.view(-1,5,2).numpy(); t=T[n]; r=[];chk=[]
    for j,k in enumerate((a-p).tolist()):
        c=wo[j,:,0]; h1=same(c,tr(n,k)); r+=[(w[j,q,0]==c[q],v[j,q,0]-v[j,q,1],vo[j,q,0]-vo[j,q,1]) for q in range(min(h1+1,5)) if q==0 or list(w[j,:q,0])==list(c[:q])]; chk.append(abs(float(t['lin_val'][k,0,0]-t['lin_val'][k,0,1])-float(vo[j,0,0]-vo[j,0,1])))
    show(f'BODY card, equal input rows / CPU original {n}',r); print('   check: this head against the cached CPU margins, word 1, most',f'{max(chk):.4f}')
