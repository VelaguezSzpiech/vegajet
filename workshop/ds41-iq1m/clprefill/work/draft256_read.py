"""draft256_read.py LOG | test : reading rules of draft256.sh, fixed on 26 Dec 2026 before the run. Exit 1 = refuted or incomplete.
CORRECT, at 262,336: the own steps of today's arm (SPEC-NEWBITS) AND of the new arm (SPEC-NEWBITS-OWN) give every logit row bit for bit with both sets of switches; behind the last step of each
 of the five passes the cards hold what the host holds. If the short place at 12,672 found time for its bits, they must be equal too; what it left open is named and does not refute.
ACTIVE: csarows and p8 on all cards, idxscan, gudeal, downtoks; longchain and the split index.
LONG SWITCHES (added on 26 Dec after slots1m, before any run): LONG_CHAIN for every number of rows that occurs in the steps of the draft arms and plain, INDEX_SPLIT at layer 20 from 2 rows and at 2, 8, 14 from 3 rows on (idxsplit::cuts at these places: one row is not split here, two only at layer 20);
 every pass must report bits 49 and 56 to 58 in opt_m1 and opt_m6 (SPEC DIAG), because the lines come once per process. A row count without them refutes.
KEPT needs also: in both pairs (passes 1 and 2, passes 4 and 3) the new arm is faster, and over both at least HALF of the forecast. FORECAST +14.3 % (78.0 -> 89.2 tok/s), DERIVED from the steps MEASURED at 12,480, where the
 same text goes on, and the passes MEASURED in all1b (longctx/forecast256.py). Same steps for both arms: +12.1 %, 2,892 us per step.
WORDS: another first word, against plain or today, is reported with margin and relL2, and "JUMP" stays "JUMP" (limit unchanged); with equal bits on both arms' steps it does not decide about the kernels.
 A replay that does not repeat its own words refutes. Words per step more than 15 % away from 12,480 (today 2.09, new 2.20): times by rows only, no "writing speed", and no verdict on the gain."""
import re,sys
from statistics import median
FAR,NEAR='262336','12672'; OLD='dspark-lazy-prune'; NEW=OLD+'-new'; FC=14.3; WPS={OLD:2.09,NEW:2.20}
LONG=1<<49|7<<56; LINES=(('LONG_CHAIN ran layers=8',1),('INDEX_SPLIT ran layers=20',2),('INDEX_SPLIT ran layers=2,8,14',3)) # line, from how many rows on
def read(t):
    bad=[];out=[]
    runs=[(a,p,int(n),int(s),float(m)) for a,p,n,s,m in re.findall(r'MEASURED SPEC (\S+) \S+@(\d+) prompt=\d+ tokens=(\d+) steps=(\d+) .*?ms/token=([\d.]+) tok/s=',t)]
    far=[r for r in runs if r[1]==FAR]; order=[r[0] for r in far]
    if order!=['plain',OLD,NEW,NEW,OLD]: bad.append(f'passes at {FAR}: {order}')
    def bits(place):
        r=[]
        for tag,who in(('SPEC-NEWBITS',"today's own steps"),('SPEC-NEWBITS-OWN',"the new arm's own steps")):
            b=re.findall(rf'MEASURED {tag} {re.escape(NEW)} \S+@{place}: .*? (\d+) of (\d+) logit rows compared, first other bits at (\d+) .*? (PASS|FAIL)',t); ok=len(b)==1 and b[0][3]=='PASS' and b[0][0]==b[0][1] and int(b[0][0])>0
            out.append(f'{place}: {who}: '+(f'{b[0][0]} of {b[0][1]} logit rows compared, '+('all bit-equal' if ok else f'DIFFER, first {b[0][2]}') if b else 'not compared')); r.append(ok if b else None)
        return r
    n=bits(NEAR); f=bits(FAR)
    if False in n: bad.append(f'{NEAR}: bits differ')
    if f!=[True,True]: bad.append(f'{FAR}: bits of both arms not proved')
    c=re.findall(r'MEASURED SPEC-CARDS (\S+) \S+@(\d+): (\d+) areas differ .*? (PASS|FAIL)',t); g=[x for x in c if x[1]==FAR]; out.append(f'cards against host: {sum(x[3]=="PASS" for x in c)} of {len(c)} passes equal')
    if len(g)!=5 or any(x[3]!='PASS' for x in c): bad.append(f'cards against host: {len(g)} of 5 passes at {FAR}, or differing')
    for r in range(3):
        if not re.search(rf'CSAROWS active card={r}',t): bad.append(f'csarows not active on card {r}')
        if not all(re.search(rf'DENSEP8 active card={r} rows={m}\b',t) for m in(1,2,3)): bad.append(f'p8 not active on card {r}')
    for w in(r'IDXSCAN active rows=\d+ pos=26\d{4}',r'LONG_CHAIN ran layers=8 rows=\d+ pos=26\d{4}',r'INDEX_SPLIT ran layers=20 rows=\d+ pos=26\d{4}',r'INDEX_SPLIT ran layers=2,8,14 rows=\d+ pos=26\d{4}',r'GU_DEAL ran launches=[1-9]',r'DOWN_TOKS ran launches=[1-9]'):
        if not re.search(w,t): bad.append('not active: '+w.split(r' rows')[0].split('=[')[0])
    occ=sorted({int(m) for m in re.findall(rf'SPEC STEP \S+ \S+@{FAR} s=\d+ rows=(\d)',t)}|({1} if order else set()))
    for m in occ:
        for w,least in LINES:
            if m>=least and not re.search(rf'{w} rows={m} pos=26\d{{4}}',t): bad.append(f'{w} missing at {m} rows')
    out.append(f'rows that occur: {occ}; long switches looked for at each')
    dg=re.findall(rf'SPEC DIAG (\S+) \S+@{FAR}: .*?opt_m1=0x(\w+) opt_m6=0x(\w+)',t)
    if len(dg)!=5: bad.append(f'switches reported by {len(dg)} of 5 passes')
    for a,x,y in dg:
        for who,v in(('1 row',x),('2 to 6 rows',y)):
            if int(v,16)&LONG!=LONG: bad.append(f'{a}: long switches off at {who} (0x{v})')
    for l in re.findall(r'MEASURED (SPEC-(?:PAIR-TIE|TIE) [^\n]*)',t):
        m=re.match(r'(SPEC-\S+) (\S+) \S+@(\d+) token (\d+) (\S+) (\d+) (?:new|draft arm) (\d+): (NEAR TIE|JUMP|NOT REPRODUCED) \|',l); q=re.search(r'relL2 plain/draft (\S+), plain row: margin top1-top2 (\S+),',l)
        if m: out.append(f'{m[3]}: {m[2]} first other word at {m[4]} against {m[5]} ({m[6]} -> {m[7]}): {m[8]}'+(f', relL2 {float(q[1]):.3f}, margin {q[2]}' if q else ''))
        if ' NOT REPRODUCED ' in l: bad.append('a replay does not repeat its words: '+l[:70])
    out+=re.findall(r'SPEC LONG no time[^\n]*',t)
    if re.search(rf'SPEC LONG no time[^\n]*@{FAR}',t): bad.append(f'something found no time at {FAR}')
    st={}
    for a,m,w in re.findall(rf'SPEC STEP (\S+) \S+@{FAR} s=\d+ rows=(\d) keep=\d+ wall=[\d.]+ms target=([\d.]+)ms',t): st.setdefault((a,int(m)),[]).append(float(w))
    save=k=0
    for m in range(1,7):
        o,w=st.get((OLD,m),[]),st.get((NEW,m),[])
        if len(o)>2 and len(w)>2: d=median(o)-median(w); out.append(f'{m} rows: target step {median(o):.2f} -> {median(w):.2f} ms, saved {d:+.2f} ({len(o)} and {len(w)} steps)'); save+=d*len(o); k+=len(o)
    if k: out.append(f'same row mix: {1000*save/k:.0f} us per step')
    if order==['plain',OLD,NEW,NEW,OLD]:
        w={a:sum(r[2] for r in far if r[0]==a)/sum(r[3] for r in far if r[0]==a) for a in(OLD,NEW)}; like=all(abs(w[a]/WPS[a]-1)<=.15 for a in w)
        out.append(f'words per step: today {w[OLD]:.2f}, new {w[NEW]:.2f} (12,480: {WPS[OLD]}, {WPS[NEW]})')
        if not like: bad.append('words per step more than 15 % away from 12,480: times by rows only, no writing speed'); return out,bad
        pair=[100*(far[a][4]/far[b][4]-1) for a,b in((1,2),(4,3))]; ms={a:sum(r[2]*r[4] for r in far if r[0]==a)/sum(r[2] for r in far if r[0]==a) for a in('plain',OLD,NEW)}; gain=100*(ms[OLD]/ms[NEW]-1)
        out.append(f'262,336 WRITING: plain {1000/ms["plain"]:.1f} tok/s, today {1000/ms[OLD]:.1f}, new {1000/ms[NEW]:.1f}: {gain:+.1f} %, forecast {FC:+.1f} %; pairs '+', '.join(f'{x:+.1f} %' for x in pair))
        if min(pair)<=0: bad.append('not faster in both pairs')
        if gain<FC/2: bad.append(f'gain {gain:.1f} %, less than half of {FC} %')
    return out,bad
def test():
    def log(new=11.2,own='PASS',near='PASS',cards='PASS',word='JUMP',steps=87,scan=1,no='',n=191,lost=None,opt='70220005f5b5ffa'):
        t=''.join(f'CSAROWS active card={r} kernel=x\n'+''.join(f'DENSEP8 active card={r} rows={m}\n' for m in(1,2,3)) for r in range(3))+''.join(f'{w} rows={m} pos=262144 x\n' for w,least in LINES for m in(1,3) if m>=least and (w,m)!=lost)+'GU_DEAL ran launches=5 x\nDOWN_TOKS ran launches=9 x\n'+('IDXSCAN active rows=6 pos=262144\n' if scan else '')
        for p,arms in((f'p12k_on@{NEAR}',('plain',NEW,OLD)),(f'p256k@{FAR}',('plain',OLD,NEW,NEW,OLD))):
            for a in arms:
                m,s={'plain':(16.5,191),OLD:(12.8,91),NEW:(new,steps)}[a]; t+=f'MEASURED SPEC {a} {p} prompt=1 tokens=191 steps={s} raw=4 tok/step=2.0 ms/token={m} tok/s=1 x\n'+''.join(f'SPEC STEP {a} {p} s={i} rows=3 keep=2 wall={m}ms target={m}ms\n' for i in range(4))+f'SPEC DIAG {a} {p}: x opt_m1=0x7022000df597ffa opt_m6=0x{opt} y\n'+f'MEASURED SPEC-CARDS {a} {p}: 0 areas differ behind the last step at 5, 400 ms {cards}\n'
            v=near if NEAR in p else own
            if near or FAR in p: t+=f"MEASURED SPEC-NEWBITS {NEW} {p}: same steps with today's and the new switches, 191 of 191 logit rows compared, first other bits at 0 (0 = none) PASS\nMEASURED SPEC-NEWBITS-OWN {NEW} {p}: the new arm's own steps with today's and the new switches, {n} of 191 logit rows compared, first other bits at 0 (0 = none) {v}\n"
            t+=f'MEASURED SPEC-PAIR-TIE {NEW} {p} token 46 today 20 new 22: {word} | largest logit difference plain/draft 3.9318, plain/plain 0.0000, relL2 plain/draft 2.775e-01, plain row: margin top1-top2 0.0029, gap\n'
        return t+no
    r=lambda **k: read(log(**k))[1]
    assert not r(),r(); assert 'JUMP, relL2 0.278, margin 0.0029' in '\n'.join(read(log())[0]) and not r(near='')
    for k in(dict(new=12.0),dict(new=13),dict(own='FAIL'),dict(near='FAIL'),dict(cards='FAIL'),dict(word='NOT REPRODUCED'),dict(steps=70),dict(scan=0),dict(no=f'SPEC LONG no time for arm 41 at p256k@{FAR}\n'),dict(n=100)): assert r(**k),k
    assert not r(no=f'SPEC LONG no time for the bit comparison at p12k_on@{NEAR}\n'); assert read(log().replace(f'MEASURED SPEC {OLD} p256k','x',1))[1]
    for x in((LINES[0][0],1),(LINES[0][0],3),(LINES[1][0],3),(LINES[2][0],3)): assert any('missing at' in z for z in r(lost=x)),x
    assert any('off at 2 to 6 rows' in z for z in r(opt='20005f5b5ffa')); print('PASS reader test')
if __name__=='__main__':
    if sys.argv[1]=='test': test(); sys.exit()
    o,b=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(o)); print('REFUTED OR INCOMPLETE: '+'; '.join(b) if b else 'KEPT: ALL RULES HOLD'); sys.exit(bool(b))
