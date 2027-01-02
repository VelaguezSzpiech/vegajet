"""tf_judge.py REF.f32 FROM FILE.best FIRSTPOS   best word and its logit of the cards against the exact CPU reference, by position; near ties told apart"""
import numpy as np, sys
V=120832; r=np.memmap(sys.argv[1],np.float32,'r').reshape(-1,V); f=int(sys.argv[2]); q=np.fromfile(sys.argv[3],np.dtype([('v','<f4'),('id','<u4')])).reshape(-1,3); p0=int(sys.argv[4])
for lo,hi in ((1900,2048),(2048,2304),(2304,2560)):
    n=eq=far=0; d=[]; gap=[]; nll=[]
    for p in range(max(lo,f,p0),min(hi,f+len(r),p0+len(q))):
        c=q[p-p0]; b=c[c['v'].argmax()]; x=r[p-f]; w=int(b['id']); n+=1; t=int(x.argmax()); eq+=t==w; g=float(x[t]-x[w]); gap.append(g); far+=g>1.0; d.append(float(b['v'])-float(x[w]))
    if n: d=np.array(d); print(f'{lo}..{hi}: {n} positions, best word equal {100*eq/n:.1f} %, cards\' word lies {np.mean(gap):.3f} below the reference\'s best (mean), over 1.0 at {far}; logit difference mean {d.mean():+.3f} rms {np.sqrt((d*d).mean()):.3f}')
