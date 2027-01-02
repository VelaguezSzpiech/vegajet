"""As pairs.py, but a place counts only before the last position up to which drafttrace1 (it prints the words) PROVES that the card's own text is the recorded one, and only before the log's own first difference."""
import re,numpy as np,runpy,sys,io,contextlib
R='/srv/dev/projects/ds41-iq1m/'
with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path('pairs.py',run_name='lib'); l=runpy.run_path('live.py',run_name='lib')
lim={}
for n,k,d in l['out']: lim[n]=max(lim.get(n,0),k)
print('text proven up to answer word',lim); P=g['P']
for nm,sel in (('all five checked',lambda k:k==5),('fewer offered',lambda k:k<5),('both',lambda k:True)):
    rows=[]
    for (p,q),v in P.items():
        if q>lim.get(p,-1): continue
        x=[(a,c) for k,a,c in v.values() if sel(k)]
        if x: rows.append((p,q,np.mean([a for a,_ in x]),np.mean([c for _,c in x]),len(x)))
    d=np.array([r[2]-r[3] for r in rows]); print(f'{nm:17} {len(d)} places from {sum(r[4] for r in rows)} card steps: card {np.mean([r[2] for r in rows]):.2f} CPU original {np.mean([r[3] for r in rows]):.2f}, difference {d.mean():+.3f} +- {d.std(ddof=1)/len(d)**.5:.3f}',{p:f"{len(e)}: {np.mean(e):+.2f}" for p in sorted({r[0] for r in rows}) for e in [[r[2]-r[3] for r in rows if r[0]==p]]})
