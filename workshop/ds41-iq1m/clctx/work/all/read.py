"""read.py LOG : reading rules of allmodel.sh, written before the run (26 Dec). Exit 1 = refuted or incomplete.
Exact: arm 1 (csarows + dense p8 + idxscan) bit-equal to arm 0 for 1 to 6 rows at 1,200, 262,064 and 1,047,856; arm 0 repeats itself.
Active in arm 1, never in arm 0, read from the counted launches: p8 at 2 to 6 rows everywhere; csarows at 2 to 5 rows everywhere and at 6 rows only from 262,000 on; idxscan at 1 to 6 rows at both far places, not at 1,200.
Speed (median): at both far places the draft mix saves at least the LOW end of all/forecast.py, three rows at least 70 % of their low end, and no row count is slower than arm 0 by more than 0.3 ms.
Below that the forecast is refuted: the parts do not add up. 1,200 words: no forecast here, told only, but no row count slower by more than 0.3 ms."""
import re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent)); import forecast as f
def read(t):
    bad,out=[],[]
    A={(int(m),int(p),int(a)):(float(v),int(n)) for m,p,a,n,v in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?reps=(\d+) .*?median=([\d.]+)',t)}
    V={(int(m),int(p),int(a)):r for a,m,p,r in re.findall(r'VERDICT arm=(\d+) against arm=0 m=(\d+) pos=(\d+): (PASS|FAIL)',t)}
    for p in (1200,f.MID,f.BIG):
        s,on,far={},{},p>=f.MID; F=f.forecast(p) if far else None
        for m in f.M:
            for a in (0,1):
                if V.get((m,p,a))!='PASS': bad.append(f'rows {m} pos {p} arm {a}: bits {V.get((m,p,a),"missing")}')
            a,b=A.get((m,p,0)),A.get((m,p,1))
            if not a or not b: bad.append(f'rows {m} pos {p}: no time'); continue
            s[m]=a[0]-b[0]; on[m]=b[0]; out.append(f'rows {m} pos {p}: {a[0]:.2f} -> {b[0]:.2f} ms, saved {s[m]:.2f}'+(f', forecast {F[1][m]:.2f}, low {F[2][m]:.2f}' if far else '')+f' ({b[1]} repetitions)')
            l=' '.join(re.findall(rf'ARM LAUNCHES m={m} pos={p} arm=1 .*?first>this:(.*)',t)); new=lambda k:bool(re.search(rf'{k}\w*:0>[1-9]',l))
            for name,k,want in (('p8','dense_q5k_p8',None if m==1 else True),('csarows','csa_rows',2<=m<=5 or (m==6 and far)),('idxscan','idx_(?:scan|select16k)',far)):
                if want is not None and new(k)!=want: bad.append(f'rows {m} pos {p}: {name} {"missing" if want else "ran where it must not"} in arm 1')
            if s[m]<-.3: bad.append(f'rows {m} pos {p}: {-s[m]:.2f} ms slower')
        if len(s)==6:
            x=f.mix(s); out.append(f'pos {p}: draft mix {f.mix({m:s[m]+on[m] for m in f.M}):.2f} -> {f.mix(on):.2f} ms, saved {x:.2f}'+(f', forecast {f.mix(F[1]):.2f}, low {f.mix(F[2]):.2f}' if far else '')+f'; plain {1000/on[1]:.1f} tok/s')
            if far and x<f.mix(F[2]): bad.append(f'pos {p}: draft mix saves {x:.2f} ms, low end {f.mix(F[2]):.2f}')
            if far and s[3]<.7*F[2][3]: bad.append(f'pos {p}: three rows save {s[3]:.2f} ms, limit {.7*F[2][3]:.2f}')
    return bad,out
if __name__=='__main__':
    bad,out=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(out)); print('\n'.join('BROKEN: '+b for b in bad) or 'ALL RULES HOLD'); sys.exit(bool(bad))
