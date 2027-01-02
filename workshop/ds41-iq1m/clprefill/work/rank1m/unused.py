"""unused.py : drafts made and then not offered (one-row steps with drafted>0), and RAM waits per expert, over the four places (each place weighs the same)."""
import where,statistics as st,collections
G=collections.defaultdict(list)
for r in where.load():
    if r['arm'].startswith('dspark'): G[r['place']].append(r)
U=[];N=[];P0=[]
for p,g in G.items():
    s=[x for r in g for x in r['s']]; w=sum(x['k'] for x in s); u=[x for x in s if x['m']==1 and x['dr']>0]; o=[x for x in s if x['m']==1 and x['dr']==0]
    c=sum(x['wall']-x['tar']-x['eng'] for x in u)/w; U.append(c); N.append(len(s)/w); print(p,f"one-row steps: {len(u)} with a draft, {len(o)} without, of {len(s)}; draft time of the first {c:.2f} ms per word = {c*w/len(s):.2f} per step; wait per RAM expert {sum(x['rw'] for x in s)/sum(x['ram'] for x in s):.3f} ms")
a=st.mean(U); n=st.mean(N); print(f"mean {a:.2f} ms per word, {a/n:.2f} per step, after 0.641 {a/n*.641:.2f}")
rw=st.mean(sum(x['rw'] for r in g for x in r['s'])/sum(x['k'] for r in g for x in r['s']) for g in G.values())/n; print(f"RAM wait {rw:.3f} ms per step")
R={}
for l in open('slots_more.log'):
    q=l.split('|')
    if len(q)==6 and q[0].split()[0]!='WORST': R[q[0].strip()]=[tuple(map(float,x.split())) for x in q[1:]]
b=next(v for k,v in R.items() if k.startswith('NOW'))
for k,v in R.items():
    if k.startswith(('+412MB SPLIT 64','+412MB SPLIT 80','+412MB SPLIT 100','+412MB SPLIT 120','ALL')): 
        f=[min(1-v[i][0]/b[i][0],1-v[i][1]/b[i][1]) for i in range(5)]; print(k,'fewer fetches (smaller of count and MB): p12k %.0f %%, four texts mean %.0f %%'%(100*f[0],100*st.mean(f[1:])),'-> ms per step %.2f / %.2f, after 0.641 %.2f / %.2f'%tuple(rw*x*y for y in(1,.641) for x in(f[0],st.mean(f[1:]))))
