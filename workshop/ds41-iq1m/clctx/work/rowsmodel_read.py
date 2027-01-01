"""rowsmodel_read.py LOG : reading rules of rowsmodel.sh, written before the run (25 Dec). Exit 1 = refuted or incomplete.
Exact: arm 1 (csarows) bit-equal to arm 0 for 1 to 6 rows at every position; CSAROWS active on cards 0, 1 and 2; one row has the same launches in both arms.
Forecast = saving per launch on card 0 MEASURED in rows1a x 38 layers. At a far position the picks decide: the launch figure for 3, 5 and 6 rows was measured with
unions of 1165, 1827 and 2103 rows; the forecast is scaled between the 1,200 figure and that one by the union MEASURED in this run (line MEASURED PICKS).
Refuted: any bit differs, or 3 or 6 rows save less than HALF of the forecast (median of the timed repetitions) at any position; one row changed by more than 0.3 ms.
2, 4 and 5 rows are told; 2 and 4 rows at far positions have no launch figure, so no forecast.
Changed 26 Dec AFTER rows3b, for these reasons: (a) at 1M the watch also sees the page while it holds the same 512 picks for every row, before each real selection; such pages do not count.
(b) the first step after the text is filled in makes one copy more (caches fill); it always lands in arm 0. Only exactly one kfd_memcpy_u32 less in arm 1 and nothing else is told instead of
refuted; that csarows itself changes nothing is shown by lists.sh (same launches, grids and addresses). (c) from 26 Dec on six rows use csarows only from 1,000,000 words: where the six-row launches
are the same in both arms the time must be unchanged (0.3 ms) instead of better; from 1,000,000 words on they must differ."""
import re,sys
L=38/1000; NEAR={2:(18.19,532),3:(21.30,551),4:(38.77,570),5:(47.20,591),6:(15.22,608)}; FAR={3:(59.03,1165),5:(112.12,1827),6:(69.63,2103)}
def fore(m,union):
    s,u=NEAR[m]
    if union<=u*1.1: return s*L
    if m not in FAR: return None
    S,U=FAR[m]; return (s+(S-s)*min(1.0,max(0.0,(union-u)/(U-u))))*L
def read(t):
    bad=[]; out=[]
    A={(int(m),int(p),int(a)):(float(v),int(n)) for m,p,a,n,v in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?reps=(\d+) .*?median=([\d.]+)',t)}
    V={(int(m),int(p)):r for m,p,r in re.findall(r'VERDICT arm=1 against arm=0 m=(\d+) pos=(\d+): (PASS|FAIL)',t)}
    U={int(p):(c,[int(x) for x in u.split()],int(n)) for p,n,c,u in re.findall(r'MEASURED PICKS pos=(\d+) selections=(\d+) .*?context=(\S+) mean union by rows:([ \d]+)',t)}
    for p,(c,u,n) in list(U.items()):
        rows=[[int(x) for x in l.split()] for l in re.findall(rf'PICKS pos={p} selection=\d+ different rows picked by the first 1..6 rows: ([\d ]+?) \|',t)]; real=[x for x in rows if len(set(x))>1]
        if real: U[p]=(c,[round(sum(x[i] for x in real)/len(real)) for i in range(6)],len(real))
    pos=sorted({k[1] for k in A})
    if len(pos)<2: bad.append(f'positions measured: {pos}, at least two expected')
    for r in range(3):
        if not re.search(rf'CSAROWS active card={r} ',t): bad.append(f'csarows never ran on card {r}')
    for p in pos:
        c,u,n=U.get(p,('?',[0]*6,0)); out.append(f'pos {p} ({c}): different rows picked by 1..6 rows, mean of {n} selections: {u}')
        if n!=8: out.append(f'  told: {n} selections seen instead of 8, the forecast at {p} is uncertain')
        for l in re.findall(rf'ARM LAUNCHES m=1 pos={p} arm=1 .*first>this:(.*)',t):
            k=re.fullmatch(r' ?kfd_memcpy_u32:(\d+)>(\d+)',l.rstrip())
            if k and int(k[1])==int(k[2])+1: out.append(f'  told: one row pos {p}: one copy more in the first step after the fill (arm 0)')
            elif l.strip(): bad.append(f'one row pos {p}: launches differ: {l[:120]}')
        for m in range(1,7):
            if re.search(rf'VERDICT arm=0 against arm=0 m={m} pos={p}: FAIL',t): bad.append(f'rows {m} pos {p}: today\'s path does not repeat itself, no judgement about csarows here')
            if V.get((m,p))!='PASS': bad.append(f'rows {m} pos {p}: bits {V.get((m,p),"missing")}')
            a,b=A.get((m,p,0)),A.get((m,p,1))
            if not a or not b: bad.append(f'rows {m} pos {p}: no time'); continue
            d=a[0]-b[0]; f=0.0 if m==1 else fore(m,u[m-1]); out.append(f'rows {m} pos {p}: {a[0]:.2f} -> {b[0]:.2f} ms, saved {d:.2f}, forecast '+('none' if f is None else f'{f:.2f}')+f' ({b[1]} repetitions)')
            if m==1 and abs(d)>0.3: bad.append(f'one row changed by {d:.2f} ms at {p}')
            same=m==6 and re.search(rf'ARM LAUNCHES m=6 pos={p} arm=1 .*first>this:\s*$',t,re.M)
            if same and p>=1000000: bad.append(f'rows 6 pos {p}: csarows did not run')
            if same and abs(d)>0.3: bad.append(f'six rows changed by {d:.2f} ms at {p} with the same launches')
            if m in (3,6) and not same and d<f/2: bad.append(f'rows {m} pos {p}: saved {d:.2f} ms, less than half of {f:.2f}')
    return bad,out
if __name__=='__main__':
    bad,out=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(out)); print('\n'.join('BROKEN: '+b for b in bad) or 'ALL RULES HOLD'); sys.exit(bool(bad))
