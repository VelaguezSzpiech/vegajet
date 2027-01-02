"""passcold.py KIND..   launches of the pass on card 1 with code free / 14 (L2) / 114 cycles a line (card memory; calibrated on split_pick2, used for trace10 and ffn_first) against trace9 net. Private copy of the simulator (simcold); records are deleted."""
import sys; K=sys.argv[1:]; sys.argv=['x']; C='/srv/dev-bulk/builds/hy41/decode3/simcold'; sys.path[:0]=[C,'/srv/dev/projects/hy41-flash/decode3/work/en2new']
import card; assert card.HERE==C, card.HERE
from real import *
import os
E='/srv/dev-bulk/builds/hy41/decode3/en3k/'; fn=load(['/srv/dev-bulk/builds/hy41/split9/engrt/mod']); O='/srv/dev-bulk/builds/hy41/decode3/verify/rec/'
S=[('free',{}),('L2 14',dict(fetch=14)),('cold 114',dict(fetch=114)),('arith x0.8, 114',dict(fetch=114,valu_cost=.85)),('dram 842+, 14',dict(fetch=14,dram=488.))]
MEAS={'rows_lane8':(14.3,15.5,17.4),'rows_q8s16':(19.6,20.3,21.7),'rmi_in4':(11.2,12.2,12.5),'rmq':(12.4,13.7,14.0),'rmi_val':(5.2,7.0,7.4)}
for w in K:
    for k in (2,3,4):
        m=Mem(E+f'new-c1-k{k}.txt'); q=[x for x in m.runs if w in x[2] and x[1] not in(0,)]; q=[x for x in q if x[4]*x[5]==max(y[4]*y[5] for y in q)] if w not in('rmi_in4',) else [x for x in q if x[4]==25]; x=q[len(q)//2]; own={}
        need=[v for v in struct.unpack(f'<{len(x[7])//8}Q',x[7][:len(x[7])//8*8]) if v>=1<<40 and m.owner(v)]
        for v in need:                                           # weights: only a window of 40 MB behind the address
            o=m.owner(v)
            if o[1]>64<<20: m.all.remove(o); a=v&~4095; m.all.append((a,min(40<<20,o[0]+o[1]-a))); m.all.sort(); m.st=np.array([b for b,_ in m.all],np.uint64)
            o=m.get(v); own[o[0]]=o[1]
        f=O+f'pc-{w}-{k}.rec'
        try: r=card.launch(fn[x[2]],x[2],bytes(x[7]),(x[4]*x[6],x[5],1),(x[6],1,1),list(own.items()),threads=1,dry=False,save=f)
        except Exception as e: print(w,k,x[:7],repr(e)[:160],flush=True); continue
        p=card.Stored(f).play([d for _,d in S]); os.remove(f)
        print(f'{x[2]:30s} {x[4]}x{x[5]}x{x[6]} MEASURED {MEAS[w][k-2]:5.1f} |',' '.join(f'{n}: {y["us"]:.2f}' for (n,_),y in zip(S,p)),f'| {r["dram_b"]/1e6:.1f} MB, {r["waves_simd"]:.0f} waves a SIMD',flush=True)
