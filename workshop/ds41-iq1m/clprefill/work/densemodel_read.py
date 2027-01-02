"""densemodel_read.py LOG... : reading rule of densemodel.sh, written before the run (26 Dec). Exit 1 = refuted or incomplete.
REFUTED if, at any position: a bit of arm 1 (p8) differs from arm 0 (today), today's path does not repeat itself, p8 did not run on a card at a row count, the draft mix
(9/20/12/8/4 passes of 2/3/4/5/6 rows) saves less than HALF of 1,099 us, or one row is slower than today by more than 0.1 ms. Times: median of the repetitions, arms in turn.
FORECAST: times of dqwhole1 per layer and card replayed through dependencies and queue order of the traced six-row steps of comb2 (dq/replay.py); six rows count a mix launch of
their own (9 us), 2 to 5 rows are scaled from the six-row trace. One row against the joined o_a + o_b: dq/replay1.py, information only."""
import re,sys
W={2:9,3:20,4:12,5:8,6:4}; HALF=1099/2  # limit of the coordinator
FC={1200:({2:867,3:1024,4:1282,5:1028,6:1127},1064),262128:({2:850,3:1005,4:1258,5:997,6:1138},1045),1047920:({2:872,3:1032,4:1286,5:1055,6:1098},1071)}
def read(t,want=2):
    bad=[];out=[]
    A={(int(m),int(p),int(a)):(float(v)*1000,int(n),e) for m,p,a,n,v,e in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?reps=(\d+) .*?median=([\d.]+).*?(equal \d+/\d+)',t)}
    V={(int(a),int(m),int(p)):r for a,m,p,r in re.findall(r'VERDICT arm=(\d) against arm=0 m=(\d+) pos=(\d+): (PASS|FAIL)',t)}
    pos=sorted({k[1] for k in A})
    if len(pos)!=want: bad.append(f'positions measured: {pos}, {want} expected')
    for r in range(3):
        for m in range(1,7):
            if f'DENSEP8 active card={r} rows={m}\n' not in t: bad.append(f'p8 never ran on card {r} at {m} rows')
    for p in pos:
        s={}
        for m in range(1,7):
            if V.get((1,m,p))!='PASS': bad.append(f'pos {p}, {m} rows: bits {V.get((1,m,p),"missing")}')
            if V.get((0,m,p))=='FAIL': bad.append(f'pos {p}, {m} rows: today\'s path does not repeat itself')
            x,y=A.get((m,p,0)),A.get((m,p,1))
            if not x or not y: bad.append(f'pos {p}, {m} rows: no time'); continue
            for q in (x,y):
                a,b=q[2].split()[1].split('/')
                if a!=b or b=='0': bad.append(f'pos {p}, {m} rows: {q[2]}')
            s[m]=x[0]-y[0]; out.append(f'pos {p}, {m} rows: {x[0]/1000:.2f} -> {y[0]/1000:.2f} ms, saved {s[m]:.0f} us, forecast {FC.get(p,({},0))[0].get(m,'none')} ({y[1]} repetitions)')
        if len(s)==6:
            g=sum(W[m]*s[m] for m in W)/sum(W.values()); out.append(f'pos {p}: draft mix saves {g:.0f} us per pass, forecast {FC.get(p,({},'none'))[1]}, limit {HALF:.0f}')
            if g<HALF: bad.append(f'pos {p}: mix saves {g:.0f} us, less than {HALF:.0f}')
            if s[1]<-100: bad.append(f'pos {p}: one row slower by {-s[1]:.0f} us')
    return bad,out
def test():
    def log(d,bit='PASS',one=0,cards=3): 
        t=''.join(f'DENSEP8 active card={r} rows={m}\n' for r in range(cards) for m in range(1,7))
        for p in (1200,1047920):
            for m in range(1,7):
                for a in (0,1): t+=f'MEASURED ARM m={m} pos={p} arm={a} opt=0x0 reps=24 min=1 p25=1 median={20-a*(one if m==1 else d):.3f} p75=2 ms logits bit for bit against the first arm: equal 5/5 relL2=0\nVERDICT arm={a} against arm=0 m={m} pos={p}: {bit if a else "PASS"} (x)\n'
        return t
    assert not read(log(1.1))[0]; assert not read(log(0.56))[0]; assert read(log(0.54))[0]; assert read(log(1.1,'FAIL'))[0]; assert read(log(1.1,one=-0.11))[0]; assert not read(log(1.1,one=-0.09))[0]; assert read(log(1.1,cards=2))[0]; assert read('')[0]
    assert read(log(1.1).replace('equal 5/5','equal 4/5',1))[0]; print('reader test PASS')
def one(ts):
    # one row alone, information, no verdict of the run: all timed steps of the named logs together, median of today minus median of p8, 95 % interval by drawing the steps again
    import random,statistics as st; random.seed(1); d={}
    for t in ts:
        for p,a,v in re.findall(r'RAW ARM m=1 pos=(\d+) arm=(\d) opt=\S+ ([\d. ]+)',t): d.setdefault(int(p),{}).setdefault(int(a),[]).extend(map(float,v.split()))
    for p,v in sorted(d.items()):
        s=sorted((st.median(random.choices(v[0],k=len(v[0])))-st.median(random.choices(v[1],k=len(v[1]))))*1000 for _ in range(4000))
        print(f'pos {p}, one row, {len(v[0])}+{len(v[1])} steps: saved {(st.median(v[0])-st.median(v[1]))*1000:.0f} us, 95 % interval {s[100]:.0f} to {s[3899]:.0f}')
if __name__=='__main__':
    if sys.argv[1:2]==['one']: one([open(f,errors='replace').read() for f in sys.argv[2:]]); sys.exit()
    if sys.argv[1:]==['test']: test(); sys.exit()
    rc=0
    for f in sys.argv[1:]:
        bad,out=read(open(f,errors='replace').read()); print(f); print('\n'.join(out)); print('\n'.join('REFUTED OR INCOMPLETE: '+b for b in bad) or 'ALL RULES HOLD'); rc|=bool(bad)
    sys.exit(rc)
