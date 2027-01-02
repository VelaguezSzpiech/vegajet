"""slots_two.py: the memory of 132 full slots per card as 36 or more full ones plus smaller ones (two sizes). Same scaled counts as slots_auto.py. SIMULATED."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import slots_auto as A,slots1m_steps as Z,slots1m as S
sizes=sorted({round(float(x),3) for x in S.mb}); print('sizes of the experts, MB per card:',sizes)
def sim(q,cls): Z.seq=[x[:3] for x in q]; return A.k*Z.run(Z.refs(A.w,192,False),cls)[0]
P=A.passes['p1m']; c=[sum(x[3] for x in q)/sum(x[2] for x in q)/1000 for n,q in P]; base=[sim(q,[(A.B,64)]) for n,q in P]
res=[]
for small in [s for s in sizes if s<float(A.B)-.01]:
    for full in (36,48,64,80,100):
        n=int((132-full)*float(A.B)//small); g=[x*(b-sim(q,[(A.B,full),(small,n)])) for x,b,(m,q) in zip(c,base,P)]; res.append((min(g),max(g),full,small,n))
res.sort(reverse=True)
for r in res[:6]: print(f'{r[2]} full + {r[4]} of {r[3]:.2f} MB: saved against 64 full {r[0]:.2f} to {r[1]:.2f} ms per step')
