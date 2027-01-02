"""draft1m_read.py LOG | test : reading rules of draft1m.sh, fixed on 26 Dec 2026 before the run. Exit 1 = refuted or incomplete. The rules of draft256_read.py at 1,047,744, without the short place.
CORRECT: the own steps of today's arm (SPEC-NEWBITS) AND of the new arm (SPEC-NEWBITS-OWN) give every logit row bit for bit with both sets of switches; behind the last step of each of the five passes
 the cards hold what the host holds. ACTIVE: csarows and p8 on all cards, idxscan, gudeal, downtoks, longchain, the split index.
LONG SWITCHES (added on 26 Dec after slots1m, before any run): LONG_CHAIN and INDEX_SPLIT (layer 20; layers 2, 8, 14) for every number of rows that occurs in the steps of the draft arms and plain (idxsplit::cuts splits all six here);
 every pass must report bits 49 and 56 to 58 in opt_m1 and opt_m6 (SPEC DIAG), because the lines come once per process. A row count without them refutes.
JUDGED, changed by the coordinator on 26 Dec after draft256b and BEFORE draft1m: the time of a target step at the same mix of rows. Why: today's rows cost more at long context, so its draft rule offers fewer words, and
 after the first other word the arms write different texts. Words per step then differ (draft256b: 1.66 against 2.25) and the timed writing speed mixes kernels, draft rule and text. draft256b is NOT judged again by this rule.
 MIX = the steps of today's arm at 12,480 in prose1 and prose2, from which the forecast was made: rows 1 to 6 = 179, 28, 90, 32, 10, 26 of 365. Median target step per number of rows, RAM waits included. A number of rows with
 fewer than 3 steps in one of the arms (2 in a single pair) counts as nothing saved.
KEPT needs also: at least HALF of the forecast of 3,659 us per step = 1,830 us, and in both pairs (passes 1 and 2, passes 4 and 3) more than 0. FORECAST from longctx/forecast1m.py, unchanged: +13.1 % with the same steps in both arms.
IN WORDS PER SECOND: the same mix with 2.09 words per step FOR BOTH ARMS (764 words in those 365 steps), median whole step per number of rows. The timed writing speeds stand beside it with their words per step, forecast +15.1 %
 (66.2 -> 76.1); they are reported and decide nothing.
RAM WAITS: reported for every arm, per step and as a share of the step. Forecast 16 % plain, 19 % today, 21 % new. FLAG "WAITS DOMINATE" when they are over 30 % of the step in one of the draft arms: then the gain without
 waits is printed beside it. The flag changes no verdict: waits are part of the step time. Taking the waits off is an upper limit, part of them runs beside work of the cards.
WORDS: another first word is reported with margin and relL2, "JUMP" stays "JUMP" (limit unchanged); with equal bits on both arms' steps it does not decide about the kernels. A replay that does not repeat its words refutes."""
import re,sys
from statistics import median
FAR='1047744'; OLD='dspark-lazy-prune'; NEW=OLD+'-new'; FC=15.1; FLAG=.30; MIX={1:179,2:28,3:90,4:32,5:10,6:26}; WPS=2.09; NEED=1830
LONG=1<<49|7<<56; LINES=(('LONG_CHAIN ran layers=8',1),('INDEX_SPLIT ran layers=20',1),('INDEX_SPLIT ran layers=2,8,14',1)) # line, from how many rows on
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
    f=bits(FAR)
    if f!=[True,True]: bad.append(f'{FAR}: bits of both arms not proved')
    c=re.findall(r'MEASURED SPEC-CARDS (\S+) \S+@(\d+): (\d+) areas differ .*? (PASS|FAIL)',t); g=[x for x in c if x[1]==FAR]; out.append(f'cards against host: {sum(x[3]=="PASS" for x in c)} of {len(c)} passes equal')
    if len(g)!=5 or any(x[3]!='PASS' for x in c): bad.append(f'cards against host: {len(g)} of 5 passes at {FAR}, or differing')
    for r in range(3):
        if not re.search(rf'CSAROWS active card={r}',t): bad.append(f'csarows not active on card {r}')
        if not all(re.search(rf'DENSEP8 active card={r} rows={m}\b',t) for m in(1,2,3)): bad.append(f'p8 not active on card {r}')
    for w in(r'IDXSCAN active rows=\d+ pos=104\d{4}',r'LONG_CHAIN ran layers=8 rows=\d+ pos=104\d{4}',r'INDEX_SPLIT ran layers=20 rows=\d+ pos=104\d{4}',r'INDEX_SPLIT ran layers=2,8,14 rows=\d+ pos=104\d{4}',r'GU_DEAL ran launches=[1-9]',r'DOWN_TOKS ran launches=[1-9]'):
        if not re.search(w,t): bad.append('not active: '+w.split(r' rows')[0].split('=[')[0])
    occ=sorted({int(m) for m in re.findall(rf'SPEC STEP \S+ \S+@{FAR} s=\d+ rows=(\d)',t)}|({1} if order else set()))
    for m in occ:
        for w,least in LINES:
            if m>=least and not re.search(rf'{w} rows={m} pos=104\d{{4}}',t): bad.append(f'{w} missing at {m} rows')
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
    st={}; wl={}; at=-1; prev=None # at = pass, counted from the step lines
    for a,n,m,w,x in re.findall(rf'SPEC STEP (\S+) \S+@{FAR} s=(\d+) rows=(\d) keep=\d+ wall=([\d.]+)ms target=([\d.]+)ms',t):
        if prev is None or a!=prev[0] or int(n)<=prev[1]: at+=1
        prev=(a,int(n)); st.setdefault((a,int(m)),[]).append((at,float(x))); wl.setdefault((a,int(m)),[]).append(float(w))
    def saved(mix,least,ps=None):
        us=0
        for m,k in mix.items():
            o,w=([x for i,x in st.get((a,m),[]) if ps is None or i==ps[q]] for q,a in enumerate((OLD,NEW)))
            if len(o)>=least and len(w)>=least: us+=k*(median(o)-median(w))
        return 1000*us/sum(mix.values())
    for m in range(1,7):
        o,w=([x for _,x in st.get((a,m),[])] for a in(OLD,NEW))
        if len(o)>2 and len(w)>2: out.append(f'{m} rows: target step {median(o):.2f} -> {median(w):.2f} ms, saved {median(o)-median(w):+.2f} ({len(o)} and {len(w)} steps)')
        else: out.append(f'{m} rows: too few steps ({len(o)} and {len(w)}), counts as nothing saved')
    us=saved(MIX,3); pair=[saved(MIX,2,(1,2)),saved(MIX,2,(4,3))]; own={m:len(st.get((OLD,m),[])) for m in range(1,7)}
    out.append(f'JUDGED: {us:.0f} us per step saved at the fixed mix, forecast 3659, needed {NEED}; pairs {pair[0]:.0f} and {pair[1]:.0f}'+(f"; at today's own mix of this run {saved(own,3):.0f}" if sum(own.values()) else ''))
    both=[m for m in MIX if len(wl.get((OLD,m),[]))>2 and len(wl.get((NEW,m),[]))>2]
    if both:
        T=[sum(MIX[m]*median(wl[a,m]) for m in both)/sum(MIX[m] for m in both) for a in(OLD,NEW)]
        out.append(f'at the fixed mix and {WPS} words per step for both: whole step {T[0]:.2f} -> {T[1]:.2f} ms, {1000*WPS/T[0]:.1f} -> {1000*WPS/T[1]:.1f} tok/s, {100*(T[0]/T[1]-1):+.1f} % (rows {both})')
    if us<NEED: bad.append(f'{us:.0f} us per step, less than half of the forecast ({NEED})')
    if min(pair)<=0: bad.append('not faster in both pairs')
    wt={}
    for a,w,q in re.findall(rf'SPEC STEP (\S+) \S+@{FAR} s=\d+ rows=\d keep=\d+ wall=([\d.]+)ms .*?ram_wait=(\d+)us',t): x=wt.setdefault(a,[0,0.,0.]); x[0]+=1; x[1]+=float(w); x[2]+=int(q)/1e3
    for a in('plain',OLD,NEW):
        if a not in wt: bad.append(f'no RAM waits of {a}'); continue
        k,w,q=wt[a]; out.append(f'RAM waits {a}: {q/k:.2f} ms per step of {w/k:.2f} = {100*q/w:.0f} %')
    flag=any(a in wt and wt[a][2]>FLAG*wt[a][1] for a in(OLD,NEW))
    if flag: out.append('FLAG: WAITS DOMINATE (over 30 % of the step), writing speed is limited by experts from RAM')
    if order==['plain',OLD,NEW,NEW,OLD]:
        w={a:sum(r[2] for r in far if r[0]==a)/sum(r[3] for r in far if r[0]==a) for a in(OLD,NEW)}
        ms={a:sum(r[2]*r[4] for r in far if r[0]==a)/sum(r[2] for r in far if r[0]==a) for a in('plain',OLD,NEW)}; gain=100*(ms[OLD]/ms[NEW]-1)
        out.append(f'TIMED WRITING, decides nothing: plain {1000/ms["plain"]:.1f} tok/s, today {1000/ms[OLD]:.1f} with {w[OLD]:.2f} words per step, new {1000/ms[NEW]:.1f} with {w[NEW]:.2f}: {gain:+.1f} %, forecast {FC:+.1f} %')
        if flag:
            z={a:ms[a]*(1-wt[a][2]/wt[a][1]) for a in(OLD,NEW)}; out.append(f'WITHOUT RAM WAITS (upper limit): today {1000/z[OLD]:.1f} tok/s, new {1000/z[NEW]:.1f}: {100*(z[OLD]/z[NEW]-1):+.1f} %')
    return out,bad
def test():
    def log(save=3.6,back=None,few=0,new=12.6,own='PASS',cards='PASS',word='JUMP',steps=87,scan=1,no='',n=191,lost=None,opt='70220005f5b5ffa',wait=4000):
        p=f'p1m@{FAR}'; t=''.join(f'CSAROWS active card={r} kernel=x\n'+''.join(f'DENSEP8 active card={r} rows={m}\n' for m in(1,2,3)) for r in range(3))+''.join(f'{w} rows={m} pos=1047552 x\n' for w,least in LINES for m in range(1,7) if m>=least and (w,m)!=lost)+'GU_DEAL ran launches=5 x\nDOWN_TOKS ran launches=9 x\n'+('IDXSCAN active rows=6 pos=1047552\n' if scan else '')
        for no_,a in enumerate(('plain',OLD,NEW,NEW,OLD)):
            m,s={'plain':(18.2,191),OLD:(14.6,91),NEW:(new,steps)}[a]; t+=f'MEASURED SPEC {a} {p} prompt=1 tokens=191 steps={s} raw=4 tok/step=2.0 ms/token={m} tok/s=1 x\n'+''.join(f'SPEC STEP {a} {p} s={6*i+r} rows={r} keep=1 wall={x+3:.2f}ms target={x:.2f}ms eng=0.1ms(pf=0,l1=0,l14=0) ram=2 ram_wait={wait}us drafted=0\n'
                for i in range(4) for r in range(1,2 if a=='plain' else 7) if not(few and r==few and a==NEW) for x in[(14,22.5,27.5,33,38.4,38.6)[r-1]+(2 if back and no_==3 else 0)*2-(save if a==NEW else 0)])+f'SPEC DIAG {a} {p}: x opt_m1=0x7022000df597ffa opt_m6=0x{opt} y\n'+f'MEASURED SPEC-CARDS {a} {p}: 0 areas differ behind the last step at 5, 1400 ms {cards}\n'
        t+=f"MEASURED SPEC-NEWBITS {NEW} {p}: same steps with today's and the new switches, 191 of 191 logit rows compared, first other bits at 0 (0 = none) PASS\nMEASURED SPEC-NEWBITS-OWN {NEW} {p}: the new arm's own steps with today's and the new switches, {n} of 191 logit rows compared, first other bits at 0 (0 = none) {own}\n"
        return t+f'MEASURED SPEC-PAIR-TIE {NEW} {p} token 46 today 20 new 22: {word} | largest logit difference plain/draft 3.9318, plain/plain 0.0000, relL2 plain/draft 2.775e-01, plain row: margin top1-top2 0.0029, gap\n'+no
    r=lambda **k: read(log(**k))[1]; o=lambda **k: '\n'.join(read(log(**k))[0])
    assert not r(),r(); assert 'JUMP, relL2 0.278, margin 0.0029' in o() and 'FLAG' not in o() and 'RAM waits plain: 4.00 ms' in o() and 'JUDGED: 3600 us' in o(),o()
    assert not r(steps=70) and not r(new=15) and 'decides nothing' in o(steps=70) # words per step and the timed speed decide nothing
    assert not r(wait=12000) and 'WAITS DOMINATE' in o(wait=12000) and 'WITHOUT RAM WAITS' in o(wait=12000) and r(wait=12000,save=1.8) # the flag saves no gain that is too small
    assert not r(few=5) and '5 rows: too few steps' in o(few=5) and r(few=1,save=3.5) # one row is half of the mix: without it only 1,783 of 3,500 are counted
    for k in(dict(save=1.8),dict(save=-1),dict(back=1),dict(own='FAIL'),dict(cards='FAIL'),dict(word='NOT REPRODUCED'),dict(scan=0),dict(no=f'SPEC LONG no time for arm 41 at p1m@{FAR}\n'),dict(n=100)): assert r(**k),k
    assert read(log().replace(f'MEASURED SPEC {OLD} p1m','x',1))[1] and read(log().replace('ram_wait','x'))[1]
    for x in((LINES[0][0],1),(LINES[0][0],3),(LINES[1][0],3),(LINES[2][0],3)): assert any('missing at' in z for z in r(lost=x)),x
    assert any('off at 2 to 6 rows' in z for z in r(opt='20005f5b5ffa')); print('PASS reader test')
if __name__=='__main__':
    if sys.argv[1]=='test': test(); sys.exit()
    o,b=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(o)); print('REFUTED OR INCOMPLETE: '+'; '.join(b) if b else 'KEPT: ALL RULES HOLD'); sys.exit(bool(b))
