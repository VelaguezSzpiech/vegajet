"""costs.py : per place of the 1M scoreboard the times for sim.cpp, from the SPEC STEP lines (score1m_stack, score1n_stack). MEASURED. costs.txt: place, draft ms, measured ms/word, words/step, then per width: count, mean wall without draft, mean RAM wait, all walls."""
import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprefill/work/rank1m'); sys.dont_write_bytecode=True
import where,collections,statistics as st, numpy as np
G=collections.defaultdict(list); PL=collections.defaultdict(list)
for r in where.load(): (G if r['arm'].startswith('dspark') else PL)[r['place']].append(r)
f=open('costs.txt','w')
for p,g in G.items():
    s=[x for r in g for x in r['s']]; w=sum(x['k'] for x in s); n=len(s)
    D=sum(r['cost'][0]*(r['cost'][1]+r['cost'][2]+r['cost'][3]) for r in g)/sum(r['cost'][0] for r in g)/1e3
    C={m:[(x['wall']-(D if x['dr'] else 0),x['rw']) for x in s if x['m']==m] for m in range(1,7)}
    have=[m for m in C if len(C[m])>2 and m>1]; co=np.polyfit(have,[st.mean(a for a,_ in C[m]) for m in have],1,w=[len(C[m])**.5 for m in have])
    ms=st.mean(r['mspw'] for r in g); pl=st.mean(r['mspw'] for r in PL[p]); f.write(f"{p} {D:.4f} {ms:.4f} {w/n:.4f} {pl:.4f} {sum(x['rw'] for x in s)/n:.4f}\n"); L=[]
    for m in range(1,7):
        q=C[m] if len(C[m])>2 else [(float(np.polyval(co,m)),0.5+.9*m)]; L.append(st.mean(a for a,_ in q)); f.write(f"{len(q)} {st.mean(b for _,b in q):.3f} "+' '.join('%.3f'%a for a,_ in q)+'\n')
    # perfect knowledge, known part (steps2.py): unused drafts not made; no wrong row checked
    c=dict(zip(range(1,7),L)); W=sum(x['wall'] for x in s)
    A=sum(D for x in s if x['m']==1 and x['dr']); B=sum((x['wall']-(D if x['m']==1 and x['dr'] else 0)) if x['k']==x['m'] else c[x['k']]+(D if x['k']>1 else 0) for x in s)
    print(f"{p:14s} plain {pl:.2f} drafted {ms:.2f} ms/word, {w/n:.3f} words/step, {W/n:.2f} ms/step, draft {D:.2f} ms, made in {sum(x['dr']>0 for x in s)/n:.0%}, unused {sum(x['m']==1 and x['dr']>0 for x in s)/n:.0%}; wall without draft by rows",[round(x,1) for x in L],f"RAM wait/step {sum(x['rw'] for x in s)/n:.2f}")
    print(f"{'':14s} perfect, known part: unused drafts not made -{A/n:.2f} ms/step; also no wrong row -{(W-B)/n:.2f} ms/step -> {B/w:.2f} ms/word = {1000*w/B:.1f} tok/s; needed: {10*w/n:.2f} ms/step at today's words, or {W/n/10:.3f} words/step at today's ms/step")
