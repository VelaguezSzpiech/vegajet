"""hotslots_own.py : as hotslots.py, but the experts leave by their use in the 192 words read of the SAME text (first window only). fewer fixed experts, more slots, same card memory. The D fixed experts used least in the OTHER texts go to main memory, their card memory becomes slots of 2,498,560 bytes beside today's 64 full + 124.
Real ram::Cache (split_sim) on three cards, step sequences of slots1mb. SIMULATED; judged text never in the ranking. Prints RAM experts per draft step (scale of the p1m measurement not applied) and MB on the slowest link."""
import io,contextlib,subprocess,numpy as np,re
with contextlib.redirect_stdout(io.StringIO()): import slots_auto as A,slots1m as S,slots1m_steps as Z
B='/srv/dev-bulk/builds/ds41-iq1m-clrace3/split/'; q={t:[[x[:3] for x in y] for n,y in A.passes[t]] for t in('p1m','m1m')}; H0=S.H.copy(); full=S.siz
cnt={n:np.zeros((40,384)) for n in S.T}
for n,(v,_) in S.T.items():
    for L in range(40): cnt[n][L]=np.bincount(v[:,L].ravel(),minlength=384)/len(v)
J={'p12k':'p12k','long-fit-code':0,'long-fit-prose':0,'long-test-code':0,'long-test-prose':0}; base={}
print('text | D demoted: GB more in main memory, extra slots | RAM experts per step | MB on the slowest link | first uses only')
for t in J:
    c=sum(cnt[n] for n in S.T if n!=t and not (n.startswith('long') and t.startswith('long') and n.split('-')[1:]==t.split('-')[1:])); own=np.zeros((40,384)); rd=S.T[t][0][:192]
    for L in range(40): own[L]=np.bincount(rd[:,L].ravel(),minlength=384)
    order=[(own[L,e],c[L,e]/full[L],L,e) for L in range(40) for e in range(384) if H0[L,e]]; order.sort()
    for D in(0,200,400,800,1500):
        S.H[:]=H0
        for *_,L,e in order[:D]: S.H[L,e]=False
        free=sum(full[L]/3 for *_,L,_ in order[:D]); extra=int(free//2498560); ram=sum(full[L] for *_,L,_ in order[:D])/1e9
        with open(B+'hs.txt','w') as o:
            o.write('SIZE '+' '.join(str(int(round(float(x)*1e6))) for x in S.mb)+'\n')
            v=S.T[t][0]; win=[A.w] if t=='p12k' else [v[:383]]
            for i,w in enumerate(win):
                for j,s in enumerate(q['p1m'] if t=='p12k' else q['m1m'][i%2:i%2+1]):
                    Z.seq=s; o.write(f'RUN {t}/{i}.{j}\n')
                    for on,r,x in Z.refs(w,192,False): o.write(('W' if on else 'R')+f' {r}'+''.join(' '+str(L*1000+e) for L in range(40) for (_,e) in x[L])+'\n')
        def run(a): return np.mean([[float(y) for y in l.split()[4:6]] for l in subprocess.run([B+'sim',B+'hs.txt',*map(str,a)],capture_output=True,text=True,check=True).stdout.splitlines() if l.startswith('ONE')],axis=0)
        r=run((64,2498560,124+extra)); u=run((6000,4546560,0)); print(f'{t} | {D}: {ram:.1f} GB, +{extra} | {r[0]:.2f} | {r[1]:.1f} | {u[0]:.2f}',flush=True)
S.H[:]=H0
