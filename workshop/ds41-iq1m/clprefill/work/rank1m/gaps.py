"""gaps.py : parts of the pass at 1M and their gap above the floor, for the row mix of the four places of the target. Uses clrace3/work/stepsplit.py unchanged in method (traces targetrows2 and comb2 brought to today's
kernels, replayed with true dependencies, scaled to the MEASURED whole pass all1b); only the row mix and the times outside the pass are those of score1m_stack and score1n_stack. No trace of the new default exists."""
import sys,os,json,io,contextlib,re,statistics as st,collections
P='/srv/dev/projects/ds41-iq1m/'; sys.path[:0]=[P+'clrace3/work',os.path.dirname(os.path.abspath(__file__))]
import where
def model():
    f=os.path.dirname(os.path.abspath(__file__))+'/model.json'
    if os.path.exists(f): return json.load(open(f))
    s=open(P+'clrace3/work/stepsplit.py').read(); a="(1200,1200,'prose2','dspark-lazy-prune-new','p12k_on@12480')"; assert s.count(a)==1; s=s.replace(','+a,',')
    a="    rows=[(f,mx(pa[f]),mx(ga[f])) for f in F]"; assert s.count(a)==1; s=s.replace(a,"    DUMP=dict(pa=pa,ga=ga,al=al,rep=rep,syn=syn)\n"+a)
    g={'__name__':'y'}; old=sys.argv
    with contextlib.redirect_stdout(io.StringIO()) as o: exec(compile(s,'stepsplit','exec'),g)
    sys.argv=old; json.dump(g['DUMP'],open(f,'w')); print(o.getvalue()[:400]); return json.load(open(f))
if __name__=='__main__':
    D=model(); R=[r for r in where.load() if r['arm'].startswith('dspark')]; pl=list(dict.fromkeys(r['place'] for r in R)); F=sorted(D['pa'])
    W={}; 
    for p in pl:
        s=[x for r in R if r['place']==p for x in r['s']]; w=sum(x['k'] for x in s); W[p]={m:sum(x['m']==m for x in s)/w for m in range(1,7)}  # steps of the width per kept word
    spw=st.mean(sum(W[p].values()) for p in pl); per=lambda d,p:sum(W[p][m]*d[str(m)] for m in W[p])
    print('ms per kept word by place | mean | per step || gap alone: mean per word, per step, after 0.641 per step'); tot=0
    rows=[]
    for f in F: a=[per(D['pa'][f],p) for p in pl]; b=[per(D['ga'][f],p) for p in pl]; rows.append((f,a,st.mean(b)))
    for f,a,b in sorted(rows,key=lambda r:-r[2]): tot+=st.mean(a); print(f"{f:40s}"+' '.join(f'{x:6.2f}' for x in a)+f" | {st.mean(a):5.2f} | {st.mean(a)/spw:5.2f} || {b:5.2f} {b/spw:5.2f} {b/spw*.641:5.2f}   gap by rows "+' '.join(f"{D['ga'][f][str(m)]:.2f}" for m in range(1,7)))
    me=[]; 
    for p in pl:
        s=[x for r in R if r['place']==p for x in r['s']]; me.append(sum(x['tar']-x['rw'] for x in s)/sum(x['k'] for x in s))
    print(f'pass from the model {tot:.2f}, MEASURED target minus RAM waits {st.mean(me):.2f}, not explained by the model {st.mean(me)-tot:+.2f} ms per word'); al=st.mean(per(D['al'],p) for p in pl); print(f'all launches at the floor together save {al:.2f} per word, {al/spw:.2f} per step; steps per word {spw:.3f}')
    print('pass by rows: model',[round(D['syn'][str(m)],2) for m in range(1,7)])
