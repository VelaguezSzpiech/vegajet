"""prose_read.py LOG | test : reading rules of prose.sh, written on 26 Dec before the run. Exit 1 = refuted or incomplete.
CORRECT needs, at both places: the steps of today's arm once more with both sets of switches give every logit row bit for bit (SPEC-NEWBITS PASS); the words of a new arm equal those of
today's arm, or the first other word is a near tie (rule 0.15, SPEC-PAIR-TIE); every draft arm against plain: equal or near tie; csarows and p8 active on all three cards.
KEPT needs also: over both places and both passes the new arm writes at least HALF of the forecast faster, and it is faster at each place.
FORECAST (DERIVED before the run): prose_p12k 191 words in 92 steps, 44/6/25/8/3/6 steps of 1 to 6 rows, 11.404 ms per word; saved per step at 1,200 words: p8 0.29/0.63/0.99/0.75/1.05/1.18 ms
(dmodel2), csarows on top of p8 0/0.90/1.05/1.03/2.55/0 ms (astra2 hill2): 105 of 2,178 ms, 87.7 -> 92.1 tok/s, +5.1 %."""
import re,sys
EXTRA='@12672'; FETCH='dspark-lazy-prune-early-fetch'  # third place: arm 44 (early expert fetch) against 41, extra(), never part of the verdict
from statistics import median
FC=5.1; OLD='dspark-lazy-prune'; NEW=OLD+'-new'
def read(t,places=2,passes=2):
    t='\n'.join(l for l in t.splitlines() if EXTRA not in l)  # the proof reads its two places only
    bad=[];out=[]
    runs=re.findall(r'MEASURED SPEC (\S+) (\S+@\d+) prompt=\d+ tokens=(\d+) steps=(\d+) .*?ms/token=([\d.]+) tok/s=([\d.]+)',t)
    P=sorted({r[1] for r in runs},key=lambda x:int(x.split('@')[1]))
    if len(P)!=places: bad.append(f'{len(P)} places measured, {places} expected')
    tot={OLD:[0,0.],NEW:[0,0.]}
    for p in P:
        ms={}
        for a in (OLD,NEW):
            v=[(int(n),float(m)) for x,q,n,s,m,_ in runs if x==a and q==p]
            if len(v)!=passes: bad.append(f'{p}: {len(v)} passes of {a}, {passes} expected')
            if not v: continue
            for n,m in v: tot[a][0]+=n; tot[a][1]+=n*m
            ms[a]=sum(n*m for n,m in v)/sum(n for n,_ in v)
        if len(ms)==2:
            out.append(f'{p}: today {1000/ms[OLD]:.1f} tok/s, new {1000/ms[NEW]:.1f}, {100*(ms[OLD]/ms[NEW]-1):+.1f} %')
            if ms[NEW]>=ms[OLD]: bad.append(f'{p}: new arm not faster')
        b=re.findall(rf'SPEC-NEWBITS {re.escape(NEW)} {re.escape(p)}: .*? (\d+) of (\d+) logit rows compared.*? (PASS|FAIL)',t)
        if not b: bad.append(f'{p}: no bit comparison')
        elif b[0][2]!='PASS' or b[0][0]!=b[0][1]: bad.append(f'{p}: bits differ, {b[0]}')
        else: out.append(f'{p}: {b[0][0]} logit rows bit-equal on the same steps')
        for x,ok in re.findall(rf'SPEC-PAIR (\S+) {re.escape(p)} equal=(\d+/\d+) (PASS|OTHER WORD)',t) and re.findall(rf'SPEC-PAIR \S+ {re.escape(p)} equal=(\d+/\d+) (PASS|OTHER WORD)',t):
            out.append(f'{p}: words new against today {x} {ok}')
        n_other=len(re.findall(rf'SPEC-PAIR \S+ {re.escape(p)} equal=\d+/\d+ OTHER WORD',t)); n_tie=len(re.findall(rf'SPEC-PAIR-TIE \S+ {re.escape(p)} .*?: NEAR TIE',t))
        if n_other!=n_tie: bad.append(f'{p}: {n_other} pairs with another word, {n_tie} near ties')
        if len(re.findall(rf'SPEC-PAIR \S+ {re.escape(p)} ',t))!=passes: bad.append(f'{p}: pairs missing')
        for a in (OLD,NEW):
            e=re.findall(rf'SPEC-EQUAL {re.escape(a)} {re.escape(p)} equal=\S+ (PASS|FAIL)',t); w=re.findall(rf'SPEC-TIE {re.escape(a)} {re.escape(p)} token.*?: (NEAR TIE|JUMP|NOT REPRODUCED)',t)
            if len(e)!=passes: bad.append(f'{p}: {a} not compared with plain')
            if e.count('FAIL')!=len(w) or any(x!='NEAR TIE' for x in w): bad.append(f'{p}: {a} against plain: {e.count("FAIL")} differ, verdicts {w}')
    for r in range(3):
        if not re.search(rf'CSAROWS active card={r}',t): bad.append(f'csarows not active on card {r}')
        if not all(re.search(rf'DENSEP8 active card={r} rows={m}\b',t) for m in (1,2,3)): bad.append(f'p8 not active on card {r}')
    st={}
    for a,m,w in re.findall(r'SPEC STEP (\S+) \S+ s=\d+ rows=(\d) keep=\d+ wall=[\d.]+ms target=([\d.]+)ms',t): st.setdefault((a,int(m)),[]).append(float(w))
    save=n=0
    for m in range(1,7):
        o,w=st.get((OLD,m),[]),st.get((NEW,m),[])
        if len(o)>2 and len(w)>2: d=median(o)-median(w); out.append(f'{m} rows: target step {median(o):.2f} -> {median(w):.2f} ms, saved {d:+.2f} ({len(o)} and {len(w)} steps)'); save+=d*len(o); n+=len(o)
    if n: out.append(f'same row mix: {1000*save/n:.0f} us per step')
    if tot[OLD][1] and tot[NEW][1]:
        o,w=(1000*tot[a][0]/tot[a][1] for a in (OLD,NEW)); g=100*(w/o-1); out.append(f'TOGETHER: today {o:.1f} tok/s, new {w:.1f}, {g:+.1f} %, forecast {FC:+.1f} %')
        if g<FC/2: bad.append(f'gain {g:.1f} %, less than half of {FC} %')
    if re.search('changed bits|FAIL:',t): bad.append('the tool reports a failure')
    return out,bad
def extra(t):
    """Extra measurement, outside the proof: early expert fetch (arm 44) against today's arm 41 at the third place, 41 44 44 41. Forecast before the run 62 to 406 us per step (clctx m2/credit.log).
    Compared: steps with the same number and rows in all four passes, only while the words are the same. Below 200 us per step it goes to DEAD_ENDS."""
    L=[l for l in t.splitlines() if EXTRA in l]; runs={OLD:[],FETCH:[]}
    for l in L:
        if m:=re.search(r'SPEC STEP (\S+) \S+ s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms',l):
            if m[1] in runs:
                if m[2]=='1': runs[m[1]].append([])
                if runs[m[1]]: runs[m[1]][-1].append((int(m[3]),int(m[4]),float(m[5])))
    o=[l.split('MEASURED ')[-1][:230] for l in L if re.search(r'MEASURED SPEC(-EQUAL|-TIE)? (%s|%s) '%(OLD,FETCH),l) and ('tok/s=' in l or 'SPEC-' in l)]
    if any(len(v)!=2 for v in runs.values()): return o+['EXTRA early fetch: not complete (%d and %d passes of 2), no verdict'%(len(runs[OLD]),len(runs[FETCH]))]
    d=[];n=0
    for q in zip(*runs[OLD],*runs[FETCH]):
        n+=1
        if len({x[:2] for x in q})>1: break   # from here on the steps are cut differently
        d.append(500*(q[0][2]+q[1][2]-q[2][2]-q[3][2]))
    if len(d)<30: return o+[f'EXTRA early fetch: only {len(d)} steps cut alike, no verdict']
    same=abs(sum(x[2] for x in runs[OLD][0][:len(d)])-sum(x[2] for x in runs[OLD][1][:len(d)]))*1000/len(d); g=sum(d)/len(d)
    return o+[f'EXTRA early fetch: {g:+.0f} us per step saved over {len(d)} like steps (forecast 62 to 406), today against itself differs by {same:.0f} us: '+('NOT CLEAR, smaller than the scatter' if abs(g)<same else 'at least 200 us' if g>=200 else 'below 200 us, DEAD_ENDS')]
def test():
    def log(new=10.8,bits='PASS',word='PASS',tie='',act=3):
        t=''.join(f'CSAROWS active card={r} kernel=x\n'+''.join(f'DENSEP8 active card={r} rows={m}\n' for m in (1,2,3)) for r in range(act))
        for p in ('p@12480','p@12864'):
            for a,m in ((OLD,11.4),(NEW,new),(NEW,new),(OLD,11.4)):
                t+=f'MEASURED SPEC {a} {p} prompt=12480 tokens=191 steps=92 raw=44 tok/step=2.0 ms/token={m} tok/s={1000/m:.1f} x\n'+''.join(f'SPEC STEP {a} {p} s={i} rows=3 keep=2 wall={m*2}ms target={m*2}ms\n' for i in range(4))
                t+=f'MEASURED SPEC-EQUAL {a} {p} equal=23/192 FAIL\nMEASURED SPEC-TIE {a} {p} token 23 plain 1 draft arm 2: NEAR TIE | x\n'
            t+=f'MEASURED SPEC-NEWBITS {NEW} {p}: same steps with today\'s and the new switches, 191 of 191 logit rows compared, first other bits at 0 (0 = none) {bits}\n'
            t+=''.join(f'MEASURED SPEC-PAIR {NEW} {p} equal=192/192 {word}\n'+(f'MEASURED SPEC-PAIR-TIE {NEW} {p} token 9 today 1 new 2: {tie} | x\n' if tie else '') for _ in range(2))
        return t
    assert not read(log())[1],read(log())
    assert not read(log(word='OTHER WORD',tie='NEAR TIE'))[1]
    for k in (dict(new=11.3),dict(new=11.5),dict(bits='FAIL'),dict(word='OTHER WORD'),dict(word='OTHER WORD',tie='JUMP'),dict(act=2)): assert read(log(**k))[1],k
    def third(gain): return ''.join(f'SPEC STEP {a} p{EXTRA} s={i} rows=3 keep=2 wall={24-(gain if a==FETCH else 0)}ms target=1ms\n' for a in (OLD,FETCH,FETCH,OLD) for i in range(1,61))
    assert read(log()+third(9)+f'MEASURED SPEC-TIE {FETCH} p{EXTRA} token 3: JUMP | x\n')==read(log())   # the extra place changes nothing in the proof
    assert 'at least 200' in extra(third(.3))[-1] and 'DEAD_ENDS' in extra(third(.1))[-1] and 'not complete' in extra(log())[-1]
    assert read(log().replace('NEAR TIE','NOT REPRODUCED',1))[1] and read(log().split('MEASURED SPEC-NEWBITS')[0])[1]; print('PASS reader test')
if __name__=='__main__':
    if sys.argv[1]=='test': test(); sys.exit()
    t=open(sys.argv[1],errors='replace').read(); o,b=read(t); print('\n'.join(o)); print('\n'.join(extra(t))); print('REFUTED OR INCOMPLETE: '+'; '.join(b) if b else 'KEPT: ALL RULES HOLD'); sys.exit(bool(b))
