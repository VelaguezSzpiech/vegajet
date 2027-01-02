"""combined_read.py LOG : reading rules of combined.sh, written before the run (25 Dec, 21:xx). Exit 1 = a rule for exactness is broken. The times give NO credit.
Exactness, each must hold at 1,200, 262,128 and 1,047,920 for one and six rows:
 1. arm 1 (all long switches) bit-equal to arm 0. One row: arm 0 has no long switch. Six rows: arm 0 has only unionorder, because without it six rows do not repeat themselves.
 2. EXACT PASS for both arms (reference with the step's own window rows).
 3. every switch ran: INDEX_SPLIT 20 and 2/8/14, LONG_CHAIN with eight layers, one and six rows; idxbatch for six rows. No fallback, no stop.
Told, not judged: six rows against single steps (limit 5e-2; split2-1m had 7.38e-2 without VJ_IQ_EXPERT_ORDER=1), running decode per arm.
Forecast, DERIVED from gains measured inside other loads (far3, far4, split2-*, long6a) and longchain's own forecast where it was not measured; ms saved per step."""
import re,sys
FORECAST={(1,262128):1.5,(6,262128):10.3,(1,1047920):3.9,(6,1047920):21.2}   # 1.5 | 4.0+3.5+2.8 | 1.3+1.0+1.6 | 9.2+9.5+2.5
# The filled context keeps the slots of the 128-word window, so a far position lands up to 127 words below the wanted one, and how far depends on the length of
# the walk (comb2: 262,032). Taken from the log; one position near each wanted one must be there.
WANT=(1200,262128,1047920)
def places(t):
    seen=sorted({int(p) for p in re.findall(r'MEASURED EXACT m=\d+ pos=(\d+) ',t)}); return {w:next((p for p in seen if 0<=w-p<128),w) for w in WANT}
def read(t):
    bad=[]; out=[]; at=places(t); POS=tuple(at.values()); FORE={(m,at[p]):v for (m,p),v in FORECAST.items()}
    V={(int(m),int(p)):r for m,p,r in re.findall(r'VERDICT arm=1 against arm=0 m=(\d+) pos=(\d+): (PASS|FAIL)',t)}
    X={}
    for m,p,a,r in re.findall(r'MEASURED EXACT m=(\d+) pos=(\d+) .*?arm=(\d+) (PASS|FAIL)',t): X[int(m),int(p),int(a)]=r
    for m in (1,6):
        for p in POS:
            if V.get((m,p))!='PASS': bad.append(f'rows {m} pos {p}: arm 1 against arm 0 {V.get((m,p),"missing")}')
            for a in (0,1):
                if X.get((m,p,a))!='PASS': bad.append(f'rows {m} pos {p} arm {a}: EXACT {X.get((m,p,a),"missing")}')
    for m in (1,6):
        for w in (rf'LONG_CHAIN ran layers=8 rows={m} ',rf'INDEX_SPLIT ran layers=20 rows={m} ',rf'INDEX_SPLIT ran layers=2,8,14 rows={m} '):
            if not re.search(w,t): bad.append('never ran: '+w)
    if not re.search(r'wave_score_mx4_m6:0>\d+',t): bad.append('never ran: idxbatch')
    for l in t.splitlines():
        if re.search(r'LONG_CHAIN stopped|(?i:fell back to|falling back|fallback taken)',l): bad.append(l[:160])
    for l in re.findall(r'VERDICT \d+ rows in one step against .*',t): out.append('told: '+l)
    A={(int(m),int(p),int(a)):float(v) for m,p,a,v in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?median=([\d.]+)',t)}
    W={(int(m),int(p),int(a)):(float(v),float(r),float(k)) for m,p,v,r,a,k in re.findall(r'MEASURED WALK m=(\d+) pos=(\d+) steps=\d+ mean=([\d.]+) .*?experts from RAM ([\d.]+) .*?arm=(\d+) of \d+ .*?all kept=([\d.]+)',t)}
    f=lambda x:'missing' if x is None else f'{x:.2f}'
    for (m,p) in sorted({k[:2] for k in A}):
        a,b=A.get((m,p,0)),A.get((m,p,1)); out.append(f'step  rows {m} pos {p}: {f(a)} -> {f(b)} ms'+(f', saved {a-b:.2f}, forecast {FORE[m,p]}' if a and b and (m,p) in FORE else ''))
    for (m,p) in sorted({k[:2] for k in W}):
        a,b=W.get((m,p,0)),W.get((m,p,1))
        if a and b: out.append(f'walk  rows {m} pos {p}: {a[0]:.2f} -> {b[0]:.2f} ms, {a[2]:.1f} -> {b[2]:.1f} words/s'+(' if every draft word is kept' if m>1 else '')+f', RAM experts per step {a[1]:.2f} / {b[1]:.2f}')
    if not W: bad.append('no walk with two arms')
    return bad,out
if __name__=='__main__':
    bad,out=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(out)); print('\n'.join('BROKEN: '+b for b in bad) or 'EXACTNESS: all rules hold'); sys.exit(bool(bad))
