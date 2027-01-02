"""idxmodel_read.py LOG : reading rules of idxmodel.sh, written before the run (26 Dec). Exit 1 = refuted or incomplete.
Exact: arm 1 (idxscan) bit-equal to arm 0 for 1 to 6 rows at every position, arm 0 repeats itself; IDXSCAN active at every row count at the far position.
1,200 words: the index chain does not run, so the kernels launched are the same and the time changes by at most 0.3 ms.
Forecast at 1M = idx/forecast2.py (idxscan with the cut selection). Refuted: 1, 3 or 6 rows save less than HALF of it (median of the timed repetitions), or the draft mix less than half. 2, 4 and 5 rows are told.
Other far positions (256K) have no forecast: refuted only if 1, 3 or 6 rows get slower by more than 0.3 ms.
Told: savings between the floor (late layers in the old order of the sum) and the forecast mean that real queries need the old order."""
import re,sys,io,contextlib,runpy
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path(str(Path(__file__).resolve().parent/'idx/forecast2.py'))
F={m:v/1000 for m,v in g['f'].items()}; W=g['W6']; LO={m:v/1000 for m,v in g['lo'].items()}
def read(t):
    bad=[]; out=[]
    A={(int(m),int(p),int(a)):(float(v),int(n)) for m,p,a,n,v in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?reps=(\d+) .*?median=([\d.]+)',t)}
    V={(int(m),int(p),int(a)):r for a,m,p,r in re.findall(r'VERDICT arm=(\d+) against arm=0 m=(\d+) pos=(\d+): (PASS|FAIL)',t)}
    pos=sorted({k[1] for k in A})
    if len(pos)<2: bad.append(f'positions measured: {pos}, at least two expected')
    ran={int(m) for m,p in re.findall(r'IDXSCAN active rows=(\d+) pos=(\d+)',t)}
    if not ran: bad.append('idxscan never ran')
    for p in pos:
        s={}
        for m in range(1,7):
            for a in (0,1):
                if V.get((m,p,a))!='PASS': bad.append(f'rows {m} pos {p} arm {a}: bits {V.get((m,p,a),"missing")}')
            a,b=A.get((m,p,0)),A.get((m,p,1))
            if not a or not b: bad.append(f'rows {m} pos {p}: no time'); continue
            d=s[m]=a[0]-b[0]; far=p>=1000000; out.append(f'rows {m} pos {p}: {a[0]:.2f} -> {b[0]:.2f} ms, saved {d:.2f}'+(f', forecast {F[m]:.2f}, floor {LO[m]:.2f}' if far else '')+f' ({b[1]} repetitions)')
            l=re.findall(rf'ARM LAUNCHES m={m} pos={p} arm=1 .*first>this:(.*)',t); new=any('idx_scan' in x or 'idx_select16k' in x for x in l)
            if p<32768 and (new or abs(d)>0.3): bad.append(f'rows {m} pos {p}: must be unchanged, {d:.2f} ms, {l}')
            if p>=32768 and not new: bad.append(f'rows {m} pos {p}: idxscan did not run')
            if m in (1,3,6) and p>=32768 and d<(F[m]/2 if far else -0.3): bad.append(f'rows {m} pos {p}: saved {d:.2f} ms, limit {F[m]/2 if far else -0.3:.2f}')
        if p>=1000000 and all(m in s for m in W):
            x=sum(W[m]*s[m] for m in W)/sum(W.values()); out.append(f'pos {p}: draft mix saves {x:.2f} ms, forecast {g["mix"]/1000:.2f}, floor {g["mixlo"]/1000:.2f}')
            if x<g['mix']/2000: bad.append(f'pos {p}: draft mix below half')
    return bad,out
if __name__=='__main__':
    bad,out=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(out)); print('\n'.join('BROKEN: '+b for b in bad) or 'ALL RULES HOLD'); sys.exit(bool(bad))
