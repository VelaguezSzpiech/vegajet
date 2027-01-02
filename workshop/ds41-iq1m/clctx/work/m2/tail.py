"""tail.py : end of a pass at 1,200: when is the last value the draft needs (state entering layer 39) ready, and how idle are the cards after it? DERIVED from MEASURED launches (targetrows2, comb2)."""
import sys,io,contextlib,statistics as st
P='/srv/dev/projects/ds41-iq1m/'; R2='/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/'; src=open(R2+'dag_r3.py').read()
for m in range(1,7):
    t=(P+'clctx/work/traces/comb2.p1200.tsv',str(m),'1') if m in(1,6) else (R2+'traces/targetrows2.p1200.tsv',str(m),'0')
    sys.argv=['d',*t]; g={'__name__':'x'}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'dag','exec'),g)
    A=[]
    for x in g['res']:
        N,dep,pure,role,Q,T,first,ht,by=g['build'](x); end=max(k.e for k in N); t38=max(k.e for k in N if k.layer==38)
        def busy(r,a,b):
            z=sorted((max(k.s,a),min(k.e,b)) for k in N if k.r==r and k.e>a and k.s<b); s=0; e=a
            for u,v in z: s+=max(0,v-max(u,e)); e=max(e,v)
            return s
        b=[busy(r,t38,end) for r in range(3)]; w=end-t38; s0=min(k.s for k in N); al=[(end-s0)-busy(r,s0,end) for r in range(3)]
        # time in which NO card works, whole pass and tail
        def none(a,b):
            z=sorted((max(k.s,a),min(k.e,b)) for k in N if k.e>a and k.s<b); s=0; e=a
            for u,v in z: s+=max(0,u-e); e=max(e,v)
            return s+max(0,b-e)
        A.append([w,*[w-y for y in b],none(t38,end),*al,none(s0,end),T])
    v=[st.median(c) for c in zip(*A)]; u=1000 if v[-1]<100 else 1
    print(f'{m} rows, pass {v[-1]:.2f}: end of layer 38 to last launch {v[0]:.3f}; idle in it card 0/1/2 {v[1]:.3f} {v[2]:.3f} {v[3]:.3f}, all three {v[4]:.3f} | whole pass idle card 0/1/2 {v[5]:.2f} {v[6]:.2f} {v[7]:.2f}, all three {v[8]:.2f}')
