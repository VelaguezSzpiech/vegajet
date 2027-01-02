"""slots_joined.py: joined program (memory from clctx/work/NOTES.md, DERIVED there): 36 + pieces of 4.55 MB. Same scaled counts as slots_auto.py."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import slots_auto as A
s=A.SLOT/1e6; now=36+int(92.4//s); priv=int(466.4//s); copies=4*int(144.2/4//s); lent=now+priv+copies; print(f'now {now}, private tile memory +{priv}, Engram copies in four pieces +{copies}: {lent} slots while writing')
for n,q in A.passes['p1m']:
    c=sum(x[3] for x in q)/sum(x[2] for x in q)/1000; e={m:A.k*A.sim(q,m) for m in(now,64,lent)}; print(f'steps of the pass with {n}: '+', '.join(f'{m} slots {x:.1f} experts' for m,x in e.items())+f'; lending saves {c*(e[now]-e[lent]):.2f} ms per step')
