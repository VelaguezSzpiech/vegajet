import sys, runpy, numpy as np, torch, time
from pathlib import Path
INS=sys.argv[1:]
sys.argv=['score.py','dspark']
torch.set_num_threads(2); torch.set_grad_enabled(False)
g=runpy.run_path('/srv/dev/projects/ds41-iq1m/draft/score.py',run_name='lib')
import dspark_ref as ref
W=g['W']; ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
normw=ck.get('mtp.2.norm.weight'); me=ck.get('mtp.2.markov_head.embed.weight'); mh=ck.get('mtp.2.markov_head.head.weight')
starts=[0,43094,86187]; counts=[43094,43093,43093]
for I in [Path(x) for x in INS if Path(x).exists()]:
    a=torch.from_numpy(np.fromfile(I/'anchor.bin','i4')).long()
    ids=torch.from_numpy(np.fromfile(I/'ids.bin','i4')).long()
    x=torch.from_numpy(np.fromfile(I/'x.bin','f4')).reshape(-1,5120)
    N=len(x); A=len(a); t0=time.time()
    hn=ref.rms(x,normw,1e-20); s_t=(hn.abs().max(1).values)/124.0
    pos=a[:,None]+torch.arange(5); prev=ids[pos].reshape(-1)
    e=me[prev.long()]
    b=torch.empty(N,129280); c_row=torch.empty(N,129280); mk=torch.empty(N,129280)
    for i in range(0,129280,8192):
        m=min(8192,129280-i); Wc=W.read('output.weight',i,m)
        b[:,i:i+m]=hn @ Wc.T
        c_row[:,i:i+m]=torch.sqrt((Wc*Wc).sum(1))[None,:]*np.sqrt(5120.0)
        mk[:,i:i+m]=e @ mh[i:i+m].T
    full=b+mk
    fb=0; amb_pass=0; amb_fb=0; pass_n=0; certfb=0
    for r in range(N):
        base=b[r]; bias=mk[r]
        eps=(0.0039453125*c_row[r]*s_t[r]+1e-4*(1+full[r].abs())).numpy()
        btop=[]; bthr=[]
        for s,cnt in zip(starts,counts):
            v,idx=torch.topk(base[s:s+cnt],256); btop.append(idx+s); bthr.append(v[-1].item())
        bunion=torch.cat(btop)
        ctab=[]; cthr=[]
        for s,cnt in zip(starts,counts):
            v,idx=torch.topk(bias[s:s+cnt],256); ctab.append(idx+s); cthr.append(v[-1].item())
        bias_cand=torch.cat(ctab)
        bound=max(bthr[k]+cthr[k] for k in range(3))
        # union dedup with base exact
        allids=torch.cat([bunion,bias_cand]); isb=torch.cat([torch.ones(len(bunion),dtype=torch.bool),torch.zeros(len(bias_cand),dtype=torch.bool)])
        vals=full[r,allids].numpy(); idsn=allids.numpy(); isbn=isb.numpy(); epsn=eps[allids.numpy()]
        d={}
        for v,idv,ib,er in zip(vals,idsn,isbn,epsn):
            rad=0.0 if ib else float(er)
            if idv in d:
                if ib: d[idv][1]=0.0
                else: d[idv][1]=min(d[idv][1],rad)
            else: d[idv]=[float(v),rad]
        arr=sorted(d.items(), key=lambda kv:(-kv[1][0], kv[0]))
        bestid,(bv,br)=arr[0]; second=arr[1][1][0] if len(arr)>1 else -1e30
        # best exact base-top score for pass test
        exact_best=float(full[r,bunion].max().item())
        # For pass we need exact winner? Actually chain score uses interval; bound check best>threshold must use exact? If base winner exact score known; if bias winner interval.
        # Here estimate pass condition using true best (upper bound)
        true_best=float(arr[0][1][0])
        # bound pass condition (best > threshold): if true best <= bound exact -> fb exact
        if true_best <= bound+1e-9:
            fb+=1
            # fallback interval scan over all vocab centered exact
            sc=full[r].numpy(); upper=sc+eps; lower=sc-eps
            j=int(np.argmax(upper)); U1=upper[j]; U2=np.partition(upper,-2)[-2] if len(upper)>1 else -1e30
            if lower[j] > U2+1e-9: certfb+=1
            else: amb_fb+=1
        else:
            pass_n+=1
            # pass interval cert check: top interval lower > max(other upper, bound)
            lo=bv-br; other_hi=max(second+ (arr[1][1][1] if len(arr)>1 else 0), bound) if len(arr)>1 else bound
            # actually need max upper of all others; approximate: compute from arr
            oh=-1e30
            for idx,(idv,(v,rad)) in enumerate(arr[1:]):
                if v+rad>oh: oh=v+rad
            if lo <= max(oh,bound)+1e-9: amb_pass+=1
    print('RESULT',I.name,'rows',N,'fb_exact',fb,'pass',pass_n,'amb_pass',amb_pass,'fb_cert',certfb,'fb_amb',amb_fb,'s %.1f'%(time.time()-t0))
