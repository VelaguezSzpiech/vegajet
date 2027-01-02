"""whole1_read.py LOG | test : reading rule of whole1.sh, fixed before the run (26 Dec, limits of the coordinator). Exit 1 = refuted or incomplete.
HOLDS only if at 1,200 words: every bit of arm 1 equals arm 0 at one to six rows and arm 0 repeats itself; at least 10 timed steps per arm and row count; at two to six rows arm 1 launched
gu_deal and down_toks; over the draft mix (9/20/12/8/4 passes of 2/3/4/5/6 rows) arm 1 saves at least 700 us per pass; three rows are faster. Saving = median of the pairs
(same round, neighbours in time, order A B B A). One row is the control: same kernels in both arms and less than 150 us apart, otherwise the run is reported as disturbed.
FORECAST per pass from gudeal2 (kernels one at a time): 858/996/1,114/1,335/1,244 us, mix 1,069; in the whole step 83 to 90 % of that, mix 890 to 1,069."""
import re,sys,random,statistics as st
W={2:9,3:20,4:12,5:8,6:4}; FC={1:0,2:858,3:996,4:1114,5:1335,6:1244}; LIMIT=700
def read(t):
    bad=[];out=[];P={}
    V={(int(a),int(m)):r for a,m,r in re.findall(r'VERDICT arm=(\d) against arm=0 m=(\d+) pos=1200: (PASS|FAIL)',t)}
    Q={(int(m),int(a)):tuple(map(int,(x,y))) for m,a,x,y in re.findall(r'MEASURED ARM m=(\d) pos=1200 arm=(\d) .*?equal (\d+)/(\d+)',t)}
    R={(int(m),int(a)):[float(x)*1000 for x in v.split()] for m,a,v in re.findall(r'RAW ARM m=(\d) pos=1200 arm=(\d) opt=\S+ ([\d. ]+)',t)}
    L={int(m):v for m,v in re.findall(r'ARM LAUNCHES m=(\d) pos=1200 arm=1 (.*)',t)}
    for m in range(1,7):
        for a in (0,1):
            if V.get((a,m))!='PASS' or not Q.get((m,a),(0,0))[1] or Q[m,a][0]!=Q[m,a][1]: bad.append(f'{m} rows, arm {a}: bits {V.get((a,m),"missing")} {Q.get((m,a))}')
        x,y=R.get((m,0),[]),R.get((m,1),[])
        if min(len(x),len(y))<10 or len(x)!=len(y): bad.append(f'{m} rows: {len(x)} and {len(y)} steps, 10 needed'); continue
        P[m]=[p-q for p,q in zip(x,y)]; new=[k for k in ('gu_deal','down_toks') if k in L.get(m,'')]
        if m>1 and len(new)<2: bad.append(f'{m} rows: new kernels in arm 1: {new}')
        if m==1 and re.search(r'vj_\w+',L.get(1,'vj_missing')): bad.append(f'one row: the arms launch different kernels: {L.get(1)}')
        out.append(f'{m} rows: {st.median(x)/1000:.2f} -> {st.median(y)/1000:.2f} ms, saved {st.median(P[m]):.0f} us, forecast {FC[m]} ({len(x)} pairs, {sum(d>0 for d in P[m])} faster)')
    if len(P)==6:
        mix=lambda f: sum(W[m]*f(P[m]) for m in W)/53; g=mix(st.median); random.seed(1)
        s=sorted(mix(lambda v: st.median(random.choices(v,k=len(v)))) for _ in range(4000)); out.append(f'draft mix: saves {g:.0f} us per pass, 95 % interval {s[100]:.0f} to {s[3899]:.0f}, forecast 890 to 1,069, limit {LIMIT}')
        if g<LIMIT: bad.append(f'mix saves {g:.0f} us, less than {LIMIT}')
        if st.median(P[3])<=0: bad.append('three rows are not faster')
        if abs(st.median(P[1]))>150: bad.append(f'control: one row differs by {st.median(P[1]):.0f} us with the same kernels, the run was disturbed')
    return bad,out
def test():
    def log(d,bit='PASS',one=0.,three=None,n=24,ker='+vj_gu_deal=13 +vj_down_toks=34',k1=''):
        t=''
        for m in range(1,7):
            g=one if m==1 else three if m==3 and three is not None else d
            t+=f'ARM LAUNCHES m={m} pos=1200 arm=1 checked=1 twins=1 no_barrier=0 first>this:{k1 if m==1 else ker}\n'
            for a in (0,1): t+=f'MEASURED ARM m={m} pos=1200 arm={a} opt=0x0 reps={n} median=1 ms logits bit for bit against the first arm: equal 5/5 relL2=0\nVERDICT arm={a} against arm=0 m={m} pos=1200: {bit if a else "PASS"} (x)\nRAW ARM m={m} pos=1200 arm={a} opt=0x0'+f' {20-a*g:.3f}'*n+'\n'
        return t
    ok=lambda *a,**k: not read(log(*a,**k))[0]
    assert ok(1.) and ok(.71) and not ok(.69) and not ok(1.,'FAIL') and not ok(1.5,three=0.) and not ok(1.5,three=-.1) and not ok(1.,one=.2) and not ok(1.,one=-.2) and ok(1.,one=.1)
    assert not ok(1.,n=9) and not ok(1.,ker='') and not ok(1.,k1=' vj_x 1>0') and read('')[0] and read(log(1.).replace('equal 5/5','equal 4/5',1))[0]; print('reader test PASS')
if __name__=='__main__':
    if sys.argv[1:]==['test']: test(); sys.exit()
    bad,out=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(out)); print('\n'.join('REFUTED OR INCOMPLETE: '+b for b in bad) or 'ALL RULES HOLD'); sys.exit(bool(bad))
