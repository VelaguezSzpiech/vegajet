"""split_dump.py OUT: streams of RAM experts for split_sim.cpp. Texts: p12k (tail of p1m) and the four long recorded texts (1,200 to 2,000 words, short context), windows of 192 words read six at a time + 191 written with the step
sequences of slots1mb (p1m passes on p12k; m1m passes on the long texts). The man pages themselves have NO recorded routes."""
import io,contextlib,sys
with contextlib.redirect_stdout(io.StringIO()): import slots_auto as A,slots1m as S,slots1m_steps as Z
o=open(sys.argv[1],'w'); o.write('SIZE '+' '.join(str(int(round(float(x)*1e6))) for x in S.mb)+'\n')
def put(name,w,seq):
    Z.seq=seq; o.write(f'RUN {name}\n')
    for on,r,s in Z.refs(w,192,False): o.write(('W' if on else 'R')+f' {r}'+''.join(' '+str(L*1000+e) for L in range(40) for (_,e) in s[L])+'\n')
q={t:[[x[:3] for x in y] for n,y in A.passes[t]] for t in('p1m','m1m')}
for i,s in enumerate(q['p1m']): put(f'p12k/{i}',A.w,s)
for t in('long-fit-code','long-fit-prose','long-test-code','long-test-prose'):
    v=S.T[t][0]
    for k,a in enumerate(range(0,len(v)-383,383)): put(f'{t}/{k}',v[a:a+383],q['m1m'][k%2])
