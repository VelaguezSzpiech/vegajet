import sys, runpy, numpy as np, torch, time
from pathlib import Path
INS=sys.argv[1:]
sys.argv=['score.py','dspark']
torch.set_num_threads(2); torch.set_grad_enabled(False)
g=runpy.run_path('/srv/dev/projects/ds41-iq1m/draft/score.py',run_name='lib')
import dspark_ref as ref
W=g['W']
ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
normw=ck.get('mtp.2.norm.weight'); me=ck.get('mtp.2.markov_head.embed.weight'); mh=ck.get('mtp.2.markov_head.head.weight')
starts=[0,43094,86187]; counts=[43094,43093,43093]
for I in [Path(x) for x in INS if Path(x).exists()]:
    a=torch.from_numpy(np.fromfile(I/'anchor.bin','i4')).long()
    ids=torch.from_numpy(np.fromfile(I/'ids.bin','i4')).long()
    x=torch.from_numpy(np.fromfile(I/'x.bin','f4')).reshape(-1,5120)
    N=len(x); A=len(a); t0=time.time()
    hn=ref.rms(x,normw,1e-20)
    s_t=(hn.abs().max(1).values)/124.0
    pos=a[:,None]+torch.arange(5); prev=ids[pos].reshape(-1)
    e=me[prev.long()]
    b=torch.empty(N,129280); c_row=torch.empty(N,129280); mk=torch.empty(N,129280)
    for i in range(0,129280,8192):
        m=min(8192,129280-i)
        Wc=W.read('output.weight',i,m)
        b[:,i:i+m]=hn @ Wc.T
        c_row[:,i:i+m]=torch.sqrt((Wc*Wc).sum(1))[None,:]*np.sqrt(5120.0)
        mk[:,i:i+m]=e @ mh[i:i+m].T
    full=b+mk
    amb=0; fb=0; winb=0; winc=0; rows=0
    nsample=min(A,2)
    for ai in range(nsample):
        for q in range(5):
            r=ai*5+q; rows+=1
            base=b[r]; bias=mk[r]
            btop=[]; bthr=[]
            for s,cnt in zip(starts,counts):
                v,idx=torch.topk(base[s:s+cnt],256)
                btop.append(idx+s); bthr.append(v[-1].item())
            bunion=torch.cat(btop)
            ctab=[]; cthr=[]
            for s,cnt in zip(starts,counts):
                v,idx=torch.topk(bias[s:s+cnt],256)
                ctab.append(idx+s); cthr.append(v[-1].item())
            bias_cand=torch.cat(ctab)
            bound=max(bthr[k]+cthr[k] for k in range(3))
            sc_b=full[r,bunion]; sc_c=full[r,bias_cand]
            eps=0.0039453125*c_row[r]*s_t[r]+1e-4*(1+full[r].abs())
            # dedup union by id; any id in base_top has exact known base -> radius 0
            allids=torch.cat([bunion,bias_cand])
            is_b=torch.cat([torch.ones(len(bunion),dtype=torch.bool),torch.zeros(len(bias_cand),dtype=torch.bool)])
            rad=torch.cat([torch.zeros(len(bunion)), eps[bias_cand]])
            # sort unique manually via numpy/dict on cpu
            vals=full[r,allids].numpy(); idsn=allids.numpy(); isbn=is_b.numpy(); radn=rad.numpy()
            d={}
            for v,idv,ib,rr in zip(vals,idsn,isbn,radn):
                if idv in d:
                    d[idv][1]=min(d[idv][1],rr) if ib else 0.0
                else:
                    d[idv]=[v, 0.0 if ib else rr]
            arr=sorted(d.items(), key=lambda kv:(-kv[1][0], kv[0]))
            bestid,(bv,br)=arr[0]; win_base = isbn[idsn==bestid][0]
            best_b=float(full[r,bunion].max().item()); best_c=float(full[r,bias_cand].max().item()); best=bv
            if best<=bound+1e-9: fb+=1
            if win_base: winb+=1
            else: winc+=1
            second_hi = max((v[0]+v[1] for idv,v in arr[1:]), default=-1e30)
            lo_b = best - br
            amb_here = lo_b <= max(second_hi, bound)+1e-9
            if amb_here: amb+=1
            if ai==0:
                print('row',q,'best_b %.4f best_c %.4f bound %.4f epsmax %.4f margin %.4f amb %d win%s'%(best_b,best_c,bound,eps[bias_cand].max().item(),best-(arr[1][1][0] if len(arr)>1 else -1e30), amb_here, 'B' if win_base else 'C'))
    print('RESULT',I.name,'rows',rows,'fb_exact',fb,'ambig_interval',amb,'win_base',winb,'win_bias',winc,'s %.1f'%(time.time()-t0))
