"""why2_read.py LOG | test : reading rule of why2.sh, fixed on 26 Dec 2026 before the run. No time of this run is a speed. prose2 stays NOT KEPT whatever comes out; the near-tie rule stays as it is.
 0. MUST: three bit lines of the new arm's steps (b, c, d) with 60 of 60 logit rows compared, 60 row lines, equal widths 2, 3 and 4, the line COMPLETE. Otherwise NO VERDICT.
 1. The repeated steps must choose word 22 at 46 again with all new switches. Otherwise the jump is NOT REPRODUCED and the run proves nothing about it.
 2. (a) today's = (b) all new in every bit -> the kernels are not the cause: LAYOUT. Any other bit -> KERNEL; (c) unequal names csarows/dense p8, (d) unequal the four expert kernels,
    neither -> only their combination. First other word, step and row are named.
 3. Undone steps: the one-by-one rows behind them must equal the pure one-by-one rows in all 60 rows. If not -> LEFTOVER: a rejected step leaves something behind (a fault, with today's switches
    a fault of today). This goes before LAYOUT. Two pure one-by-one runs must be equal too, or this point says nothing.
 4. LAYOUT is ORDINARY if today's kernels reach a distance over 0.14 (limit of a near tie) from one-by-one with equal widths of 2 to 6 rows as well, at any of the 60 words; otherwise it is
    PECULIAR to the steps of the new arm and stays under suspicion. The nudges say how far the smallest change grows; they are shown, not judged.
 5. Today's steps, if they found time, must be bit-equal (191 of 191 in prose2); if not, NO VERDICT."""
import re,sys
N=60
def read(t):
    out=[]; bits={(m[1],m[2]):(int(m[3]),int(m[4]),int(m[5]),float(m[6]),m[7]) for m in re.finditer(r'CONTROL-BITS steps-of-(\w+) \S+ a-today against (\w)-\S+: (\d+) of (\d+) logit rows compared, (\d+) differ, largest relL2 (\S+), first other: ([^\n]*)',t)}
    rows={(m[1],int(m[2])):(float(m[3]),float(m[4]),int(m[5]),int(m[6]),int(m[7])) for m in re.finditer(r'CONTROL-ROW steps-of-(\w+) \S+ word (\d+) step \d+ row \d of \d keep \d: relL2 one-by-one/a (\S+), b (\S+), choice one-by-one (-?\d+) a (-?\d+) b (-?\d+) timed',t)}
    far={(m[1],m[2]):(int(m[3]),int(m[4]),float(m[5]),float(m[6]),int(m[7]),int(m[8]),int(m[9]),float(m[10])) for m in re.finditer(r'CONTROL-FAR steps-of-(\w+) \S+ (\S+) against one-by-one: (\d+) of (\d+) rows bit-equal, relL2 median (\S+), largest (\S+) at word (\d+), over 0.05 (\d+), over 0.14 (\d+), word 46 (\S+)',t)}
    bad=[f'{k} missing or short' for k in 'bcd' if bits.get(('new',k),(0,0))[:2]!=(N,N)]+[f'width {w}' for w in(2,3,4) if ('new',f'always-{w}') not in far or far['new',f'always-{w}'][2]<0]
    if sum(('new',i) in rows and min(rows['new',i][:2])>=0 for i in range(1,N+1))!=N: bad.append('row lines')
    if 'CONTROL COMPLETE' not in t: bad.append('not COMPLETE')
    if bad: return ['NO VERDICT, incomplete: '+'; '.join(bad)],None
    out+=[m[0].replace('MEASURED ','') for m in re.finditer(r'MEASURED CONTROL-LAYOUT [^\n]*',t)]+[m[0] for m in re.finditer(r'CONTROL OPEN [^\n]*',t)]
    for (a,k),(c,n,d,w,f) in bits.items(): out.append(f'steps of {a}: today\'s switches against ({k}): {d} of {n} rows differ, largest relL2 {w:.1e}, first {f}')
    for (a,k),v in far.items(): out.append(f'{a:5} {k:20} against one-by-one: {v[0]:2} of {v[1]} bit-equal, median {v[2]:.3f}, largest {v[3]:.3f} at {v[4]}, over 0.05 {v[5]}, over 0.14 {v[6]}, word 46 {v[7]:.3f}')
    r=rows['new',46]; out.append(f'word 46 in the new arm\'s steps: one by one {r[2]}, today\'s kernels {r[3]}, new kernels {r[4]}')
    if any(bits.get(('today',k),(0,0,0))[2] for k in 'bcd'): return out+['NO VERDICT: the steps of today are not bit-equal, against prose2'],None
    if r[4]!=22: return out+['NOT REPRODUCED: the new kernels do not choose word 22 at 46 in these steps, the run proves nothing about the jump'],None
    n={k:bits['new',k][2] for k in 'bcd'}
    if any(n.values()): v='KERNEL: '+(' and '.join(x for k,x in(('c','csarows / dense p8'),('d','the four expert kernels')) if n[k]) or 'only the combination of all')
    else:
        again=far.get(('new','one-again')); und=[k for k in('undone-today-after','undone-new-after') if ('new',k) in far and far['new',k][0]<N]
        if again and again[0]<N: out.append('one by one does not repeat itself: nothing can be said about undone steps'); und=[]
        elif not again and und: out.append('undone steps differ, but the second one-by-one run is missing: open'); und=[]
        wide=[f'{w} rows ({far["new",f"always-{w}"][3]:.2f})' for w in range(2,7) if ('new',f'always-{w}') in far and far['new',f'always-{w}'][6]]
        if und: v='LEFTOVER: a rejected step leaves something behind ('+', '.join(und)+')'
        else: v='LAYOUT, '+('ORDINARY: today\'s kernels go over 0.14 as well with always '+', '.join(wide) if wide else 'PECULIAR: equal widths with today\'s kernels stay within 0.14')+('' if ('new','undone-today-after') in far else '; undone steps not checked')
    return out+['VERDICT '+v],v.replace(',',':').split(':')[0]
def test():
    def log(nb=0,nc=0,nd=0,tb=None,w=22,wide=0,left=60,again=60,skip=0,drop=''):
        t='MEASURED CONTROL-LAYOUT word 46 of the timed new arm is 22: its own steps are repeated\n'
        for a in('new','today') if tb is not None else('new',):
            for k,d in zip(('b-all-new','c-csarows-p8','d-expert-kernels'),(nb,nc,nd) if a=='new' else (tb,0,0)): t+=f'MEASURED CONTROL-BITS steps-of-{a} p@12672 a-today against {k}: 60 of 60 logit rows compared, {d} differ, largest relL2 1.0e-02, first other: word 9 (step 5, row 1 of 3, 2 kept)\n'
            for i in range(1,61-skip): t+=f'MEASURED CONTROL-ROW steps-of-{a} p@12672 word {i} step 1 row 1 of 2 keep 2: relL2 one-by-one/a 3.000e-01, b 3.000e-01, choice one-by-one 20 a {w} b {w} timed 20\n'
        for k,s,o in [(f'always-{x}',2,wide) for x in range(2,7)]+[('undone-today-after',left,0),('undone-new-after',60,0),('one-again',again,0)]:
            if k!=drop: t+=f'MEASURED CONTROL-FAR steps-of-new p@12672 {k} against one-by-one: {s} of 60 rows bit-equal, relL2 median 1.0e-02, largest 3.0e-01 at word 46, over 0.05 4, over 0.14 {o}, word 46 3.0e-01\n'
        return t+'MEASURED CONTROL COMPLETE p@12672, words 1 to 60\n'
    r=lambda **k: read(log(**k)); last=lambda **k: r(**k)[0][-1]
    assert r()[1]=='LAYOUT' and 'PECULIAR' in last() and 'ORDINARY' in last(wide=2) and r(tb=0)[1]=='LAYOUT'; assert r(nb=3,nc=3)[1]=='KERNEL' and 'csarows' in last(nb=3,nc=3) and 'expert' not in last(nb=3,nc=3)
    assert 'expert' in last(nb=1,nd=1) and 'combination' in last(nb=1); assert r(w=20)[1] is None and 'NOT REPRODUCED' in last(w=20); assert r(tb=1)[1] is None
    assert r(left=59)[1]=='LEFTOVER' and r(left=59,again=58)[1]=='LAYOUT' and r(left=59,drop='one-again')[1]=='LAYOUT' and 'not checked' in last(drop='undone-today-after')
    assert r(skip=1)[1] is None and r(drop='always-3')[1] is None and read(log().replace('COMPLETE',''))[1] is None and r(drop='always-6')[1]=='LAYOUT'; print('PASS why2_read')
if __name__=='__main__':
    if sys.argv[1]=='test': test()
    else: o,v=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(o)); sys.exit(v is None)
