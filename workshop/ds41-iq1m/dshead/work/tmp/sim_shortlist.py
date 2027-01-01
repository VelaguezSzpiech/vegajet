import sys, runpy, numpy as np, torch
from pathlib import Path
I = Path(sys.argv[1]); capf = sys.argv[2]
sys.argv = ['score.py','dspark']
g = runpy.run_path('/srv/dev/projects/ds41-iq1m/draft/score.py', run_name='lib')
import torch.nn.functional as F, dspark_ref as ref
torch.set_num_threads(2)
ck = ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
n,p,d = g['cap'](capf)
a = torch.from_numpy(np.fromfile(I/'anchor.bin','i4')).long()
me = ck.get('mtp.2.markov_head.embed.weight'); mh = ck.get('mtp.2.markov_head.head.weight')
pos = a[:,None] + torch.arange(5)
e = me[d['ids'][pos].flatten().long()]
x = ref.rms(torch.from_numpy(np.fromfile(I/'x.bin','f4')).view(-1,5120), ck.get('mtp.2.norm.weight'), 1e-20)
true = d['ids'][pos+1]
N = len(x)
b = torch.empty(N, 129280); mk = torch.empty(N, 129280)
for i in range(0,129280,8192):
    m = min(8192,129280-i)
    b[:,i:i+m] = F.linear(x, g['W'].read('output.weight', i, m))
    mk[:,i:i+m] = e @ mh[i:i+m].T
full = b + mk
base_pick = full.argmax(1)
live = (base_pick.view(-1,5)==true).long().cumprod(1)
live = torch.cat([torch.ones(len(a),1,dtype=torch.long), live[:,:-1]],1).flatten().bool()
print('rows', N, 'live', int(live.sum()))
# card split: start/count as loader
starts=[0,43094,86187]; counts=[43094,43093,43093]
Kb=Km=256
# topk local per card
bt_idx=[]; bt_val=[]; mt_idx=[]; mt_val=[]
for s,c in zip(starts,counts):
    v,idx = b[:,s:s+c].topk(Kb, dim=1)
    bt_idx.append(idx + s); bt_val.append(v)
    v,idx = mk[:,s:s+c].topk(Km, dim=1)
    mt_idx.append(idx + s); mt_val.append(v)
# global top-K thresholds
gb_v, gb_i = b.topk(Kb, dim=1); gm_v, gm_i = mk.topk(Km, dim=1)
# per-card max kth thresholds
pc_base_k = torch.stack([bt_val[r][:,-1] for r in range(3)],1).max(1).values
pc_bias_k = torch.stack([mt_val[r][:,-1] for r in range(3)],1).max(1).values
pc_thr = pc_base_k + pc_bias_k
g_thr = gb_v[:,-1] + gm_v[:,-1]
# also min-base+bias? exact condition per-card: for outside word in card r, score <= aK_r+bK_r. Since base*.bias? max over cards is safe but conservative. Could test per-word owner unknown; to prove we need max over cards of aK_r+bK_r absent per-word ownership; however if best score >= max_r(aK_r+bK_r), safe. conservative.
# candidate global ids per row: for each card, its base top and bias top
def eval_variant(Kb2,Km2,name):
    idxs=[]
    for r in range(3):
        s,c=starts[r],counts[r]
        v,ib=b[:,s:s+c].topk(Kb2,dim=1); v,im=mk[:,s:s+c].topk(Km2,dim=1)
        idxs += [ib+s, im+s]
    cand=torch.cat(idxs,1) # may have duplicates; exact max unaffected
    # gather full scores and pick
    vals=full.gather(1,cand)
    maxv, arg=vals.max(1)
    pick=cand.gather(1,arg[:,None])[:,0]
    # proof
    if Kb2==256 and Km2==256:
        thr_pc=pc_thr; thr_g=g_thr
    else:
        # recompute local thresholds for these k, global from full
        pc_b=torch.stack([b[:,starts[0]:starts[0]+counts[0]].topk(Kb2,dim=1).values[:,-1],
                          b[:,starts[1]:starts[1]+counts[1]].topk(Kb2,dim=1).values[:,-1],
                          b[:,starts[2]:starts[2]+counts[2]].topk(Kb2,dim=1).values[:,-1]],1).max(1).values
        pc_m=torch.stack([mk[:,starts[0]:starts[0]+counts[0]].topk(Km2,dim=1).values[:,-1],
                          mk[:,starts[1]:starts[1]+counts[1]].topk(Km2,dim=1).values[:,-1],
                          mk[:,starts[2]:starts[2]+counts[2]].topk(Km2,dim=1).values[:,-1]],1).max(1).values
        thr_pc=pc_b+pc_m; thr_g=b.topk(Kb2,dim=1).values[:,-1]+mk.topk(Km2,dim=1).values[:,-1]
    # use strict > for tie-safe exactness
    proved_pc = maxv > thr_pc; proved_g = maxv > thr_g
    # with fallback to full: pick exact always; hit rate tokens/step
    ok=(pick.view(-1,5)==true).long().cumprod(1)
    tok=1+ok.sum(1).float().mean().item()
    same=(pick==base_pick)
    print('MEASURED',I.name,name,'tokens %.3f'%tok,'same %.4f live %.4f'%(same.float().mean(), same[live].float().mean()),
          'pc_proved_live %.4f g_proved_live %.4f'%(proved_pc[live].float().mean(), proved_g[live].float().mean()),
          'pc_fail_live %d g_fail_live %d'%((~proved_pc[live]).sum(), (~proved_g[live]).sum()),
          'pc_fail_all %d'%((~proved_pc).sum()), 'cand_avg %.0f'%cand.shape[1])
    # equality cases
    print('   eq_pc_live %d'%( (maxv[live] == thr_pc[live]).sum()))
for kb,km in [(256,256),(256,64),(256,128),(256,512),(64,256)]:
    eval_variant(kb,km,'(%d,%d)'%(kb,km))
# exact hits full vs fallback variant
ok=(base_pick.view(-1,5)==true).long().cumprod(1)
print('MEASURED full tokens %.3f'%(1+ok.sum(1).float().mean().item()))
