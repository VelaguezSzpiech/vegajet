"""split_forecast.py: 64 full + 124 small slots (2,498,560 bytes) against 64 full, from split_one.log. Per run the smaller gain of counting experts and counting MB on the slowest link; p12k with the scale and the cost of its own pass."""
import io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): import slots_auto as A
C=[sum(x[3] for x in q)/sum(x[2] for x in q)/1000 for n,q in A.passes['p1m']]; cm=np.mean([sum(x[3] for x in q)/sum(x[2] for x in q)/1000 for n,q in A.passes['m1m']]); R={}
for l in open('split_one.log'):
    p=l.split()
    if p[0]!='ONE': continue
    t,i=p[1].split('/'); a,am,b,bm=map(float,p[2:]); c=C[int(i)] if t=='p12k' else cm; R.setdefault(t,[]).append((c*A.k*a*min(1-b/a,1-bm/am),A.k*a,A.k*b))
for t,v in R.items(): print(f'{t}: {len(v)} runs, RAM experts per step {np.mean([x[1] for x in v]):.1f} -> {np.mean([x[2] for x in v]):.1f}, saved {min(x[0] for x in v):.2f} to {max(x[0] for x in v):.2f} ms per step, mean {np.mean([x[0] for x in v]):.2f}')
