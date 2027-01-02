#!/usr/bin/env python3
"""r2_read.py LOG | start < dry log | test : rules of R2. Fixed on 26 Dec 2026 BEFORE ANY RUN; changed on the same day, still before any run, after clctx's audit AUDIT-STACK1 and by order of the coordinator:
"repeats" split in three, two of them may be OPEN; the program's own end verdict and all 36 memory readings are asked for. No limit was loosened. PASS exit 0, FAIL exit 1, OPEN exit 3.
 default   the start line says 188 slots (64 + 124 of 2498560), two sizes and p8 matrices, each by default; 120 matrices per card are p8; every pass ran with the switches ship-row1 / ship-rows
 whole     plain, plain-again, dspark, dspark, plain-again at p1m@1047744, 191 words each, nothing found no time, the program ended with "prefill comparison PASS", no cut by the heat guard
 memory    lowest value at least 64 MiB, no failed reading, all 36 readings: 3 cards x (draft loaded + 5 passes x (begun + ended) + end of the text)
 cards     every SPEC-CARDS line PASS, no SPEC-PROBE CARD line; every replay was followed by a reading of the cards that found no difference
 repeats   both plain-again passes write the words of plain, all their steps compared and EQUAL; no comparison of the whole run with the same switches DIFFERS or is broken off
 replays   the steps of plain up to the other word of a draft pass, replayed twice (plain-A, plain-B), all compared and EQUAL. A draft pass left the words of plain and the replays are missing: FAIL. No draft pass left them, so the program replays nothing: OPEN
 own steps a draft pass that left the words of plain is replayed with its own steps and its replay must repeat its timed words. Both passes cut their steps alike up to there: replayed once, PASS.
           Cut differently: the second replay has a partner only for the common steps, those must be EQUAL; the rest is OPEN. No draft pass left the words of plain: OPEN
 drafts    where a drafted pass leaves the words of plain the verdict is NEAR TIE; JUMP, NOT REPRODUCED or no verdict fails the rule and has to be explained, the default is not cleared by this run then
RESULT: one FAIL = FAIL. No FAIL, something OPEN = OPEN: what was compared holds, what is named as open was not shown; neither a pass nor a failure of the default. Otherwise PASS.
Only told: experts from RAM and wait per word of every pass, words per step, times. The times of plain contain the probe: NO SPEED LEVEL, nothing for the scoreboard.
What R2 does not show: another text, a text really read to 1M (the state is built), chat, whether the default is faster."""
import re,sys
AT='p1m@1047744'; PASSES=['plain','plain-again','dspark-lazy-prune','dspark-lazy-prune','plain-again']
def start(t):
    m=re.search(r'^SPEC STACK slots per card (\d+): (.*)$',t,re.M); s=m[0] if m else ''
    return bool(m) and m[1]=='188' and re.search(r'64 of 4546560.*124 of 2498560',s) is not None and len(re.findall(r'default',s))>=3 and re.search(r'p8 \(default\)',s) is not None and 'named' not in s.split('dense matrices')[0], s[:400]
def read(t):
    r=[]; add=lambda n,ok,x='':r.append((n,None if ok is None else bool(ok),str(x)[:520])); e=re.escape(AT)
    ok,s=start(t); mat=re.findall(r'^SPEC MATRICES VJ_IQ_DENSE_P8=1: (\d+ \d+ \d+) matrices',t,re.M); d=re.findall(rf'^SPEC DIAG (\S+) {e}: .*?opt_m1=(\S+) opt_m6=(\S+)',t,re.M)
    add('default',ok and mat and set(mat)=={'120 120 120'} and [x[0] for x in d]==PASSES and {x[1:] for x in d}=={('0x7422000df597ffa','0x476228125f5b5ffa')},s+' '+str(mat)+' '+str(sorted({x[1:] for x in d})))
    h=re.findall(rf'^MEASURED SPEC (\S+) {e} prompt=1047744 tokens=(\d+) steps=(\d+) .*?tok/step=([\d.]+) ms/token=([\d.]+)',t,re.M); late=re.findall(r'^SPEC LONG no .*$',t,re.M)
    add('whole',[x[0] for x in h]==PASSES and all(x[1]=='191' for x in h) and not late and 'MEASURED phase work_s=' in t and re.findall(r'^prefill comparison (\w+)',t,re.M)==['PASS'] and bool(re.search(r'^peak memory C',t,re.M)) and not re.search('CARD GUARD',t),[x[:3] for x in h]+late+re.findall(r'^(?:prefill comparison|SPEC draft part) .*$',t,re.M))
    m=re.findall(r'^MEASURED SPEC-MEMORY lowest: (-?\d+) bytes left under 31.5 GiB, card (\d) at (\S+), (\d+) readings, (\d+) failed',t,re.M)
    add('memory',len(m)==1 and int(m[0][0])>=67108864 and int(m[0][3])==36 and m[0][4]=='0',m)
    q=re.findall(rf'^MEASURED SPEC-EQUAL (dspark\S*) {e} equal=(\d+)/(\d+) (PASS|FAIL)',t,re.M); v=re.findall(rf'^MEASURED SPEC-TIE (dspark\S*) {e} token (\d+) .*?: (NEAR TIE|JUMP|NOT REPRODUCED|[A-Z][A-Z ]+) \|',t,re.M); other=[x for x in q if x[3]=='FAIL']
    p=re.findall(rf'^MEASURED SPEC-PROBE (\S+) {e}: (\d+) of (\d+) steps compared with (\S+), first difference in step (\d+) \(0 = none\) (EQUAL|DIFFERS)',t,re.M); alone=re.findall(rf'^SPEC-PROBE (\S+-replay) {e}: (\d+) steps kept, no earlier pass',t,re.M)
    full=lambda x:x[1]==x[2] and x[1]!='0' and x[5]=='EQUAL'; sh=lambda l:[' '.join(x[:3])+' '+x[5] for x in l]; ag,A,B=([x for x in p if x[0]==n] for n in ('plain-again','plain-A','plain-B')); own=[x for x in p if re.fullmatch(r'dspark\S*-replay',x[0])]; left=[x for x in other if x[1]!='0']; replays=len(A)+len(B)+len(own)+len(alone)
    c=re.findall(r'^MEASURED SPEC-CARDS (\S+) .* (PASS|FAIL)$',t,re.M); pc=re.findall(r'^MEASURED SPEC-PROBE CARDS .*?: (read|CANNOT BE READ), (\d+) areas',t,re.M); bad=re.findall(r'^SPEC-PROBE CARD .*$',t,re.M)
    add('cards',len(c)>=5 and all(x[1]=='PASS' for x in c) and len(pc)>=replays and all(x==('read','0') for x in pc) and not bad,f'{len(c)} passes, {replays} replays, {len(pc)} probe readings {bad[:1]}')
    eq=[x for x in re.findall(rf'^MEASURED SPEC-EQUAL (\S+) {e} equal=(\d+)/(\d+) (PASS|FAIL)',t,re.M) if x[0]=='plain-again']; dif=re.findall(r'^SPEC-PROBE .*(?:differs from|NOT COMPLETE).*$',t,re.M)+[' '.join(x) for x in p if x[5]!='EQUAL']
    add('repeats',len(eq)==2 and all(x[3]=='PASS' for x in eq) and len(ag)==2 and all(x[3]=='plain' and full(x) for x in ag) and not dif,dif[0] if dif else sh(ag))
    if left: add('replays',A and len(A)==len(B) and all(full(x) for x in A+B),sh(A+B) or 'a draft pass left the words of plain, but nothing was replayed')
    else: add('replays',None if not A+B else all(full(x) for x in A+B),'nothing was replayed: no draft pass left the words of plain behind the first; compared: plain with plain only')
    told_own=re.findall(rf'^MEASURED SPEC-REPLAY dspark\S* {e} token (\d+): (.*)$',t,re.M); twins=len(re.findall(rf'^MEASURED SPEC-TIE dspark\S* {e} .*same steps as an earlier pass of this arm, replayed once',t,re.M)); ran=len(own)+len(alone); part=[x for x in own if x[1]!=x[2]]
    if not left: add('own steps',None if not ran else False,'nothing was replayed: no draft pass left the words of plain behind the first; the bits of the draft steps were not compared')
    elif any(x[5]!='EQUAL' or x[1]=='0' for x in own) or not ran or ran+twins!=len(left) or len(told_own)!=ran or not all('arm repeats its timed words' in x[1] for x in told_own): add('own steps',False,(sh(own),alone,twins,told_own))
    elif part or (ran>1 and not own) or len(alone)>1: add('own steps',None,f'words repeated in {ran} replays; bits equal: {", ".join(x[1]+" of "+x[2]+" steps" for x in own) or "none compared"}; without a partner, the draft passes cut them differently: {sum(int(x[2])-int(x[1]) for x in part)+sum(int(x[1]) for x in alone[1:])} steps')
    else: add('own steps',True,f'{ran} replays repeat their timed words, {twins} passes with the same steps; compared bit for bit: {sh(own)}')
    add('drafts',len(q)==2 and len(v)==len(other) and all(x[2]=='NEAR TIE' for x in v) and sorted(x[1] for x in v)==sorted(x[1] for x in other),(q,v))
    told=[f'TOLD {a:18} {st:>4} steps, {ws} words a step, {f} experts from RAM and {int(w)/1000:.2f} ms wait per word ({ms} ms per word{", contains the probe" if a.startswith("plain") else ", beside a probe"})' for (a,_,st,ws,ms),(f,w) in zip(h,re.findall(rf'^MEASURED SPEC counts \S+ {e}: .*?; per word RAM experts ([\d.]+), wait (\d+) us',t,re.M))]
    return r,told
def verdict(r): return 'FAIL' if any(x[1] is False for x in r) else 'OPEN' if any(x[1] is None for x in r) else 'PASS'
CARDS='/srv/dev/projects/ds41-iq1m/main/work/cards/'; TOOLS='1ac847c0' # a commit, not a worktree
def tool(f): import subprocess; return subprocess.run(['git','-C','/srv/dev/projects/ds41-iq1m/clrace3/src','show',f'{TOOLS}:tools/{f}'],capture_output=True,text=True,check=True).stdout
def test():
    # Text of the test: the real log ms1_r2 of 26 Dec, which passed. Lines it does not show are built from it, and the words in them must stand in the text of the program.
    t=open(CARDS+'ms1_r2.log',errors='replace').read(); r,_=read(t); assert all(x[1] for x in r),r; n=0
    prog=''.join(tool(f) for f in ('iq_spec_decode.hpp','iq_spec_watch.hpp','iq_spec_replay.hpp','iq_prefill_decode.cpp')); card=open('/srv/dev/projects/ds41-iq1m/card.sh').read()
    for x in ('SPEC LONG no time for arm %d at %s','SPEC draft part FAIL: %s','SPEC-PROBE CARD %s %s %s: card %u','CANNOT BE READ','NOT COMPLETE','DIFFERS','"JUMP"','NOT REPRODUCED','NEAR TIE','%s LEAVES its timed words at','%s repeats its timed words','same steps as an earlier pass of this arm, replayed once','steps kept, no earlier pass had these words, steps and switches'): assert x in prog,x
    assert 'CARD GUARD' in card
    L=t.split('\n'); one=lambda x,k=0:[l for l in L if re.match(x,l)][k]; e=re.escape(AT)
    PA,PB=(one(rf'MEASURED SPEC-PROBE plain-{x} {e}') for x in 'AB'); AG=one(rf'MEASURED SPEC-PROBE plain-again {e}'); OWN=one(r'SPEC-PROBE dspark\S*-replay '); CARD=one('MEASURED SPEC-PROBE CARDS'); LEFT=one(rf'MEASURED SPEC-EQUAL dspark\S* {e}'); T1,T2=(one('MEASURED SPEC-TIE',k) for k in (0,1)); REP=one('MEASURED SPEC-REPLAY'); C1=one('MEASURED SPEC-CARDS'); EQ=one('MEASURED SPEC-EQUAL plain-again')
    for rule,a,b in (('default','per card 188','per card 36'),('default','two sizes default','two sizes named'),('default','120 120 120','120 119 120'),('default','opt_m6=0x476228125f5b5ffa','opt_m6=0x20005f5b5ffa'),('whole','\npeak memory C','\nx'),('whole','prompt=1047744 tokens=191','prompt=1047744 tokens=190'),('whole','MEASURED phase work_s','SPEC LONG no time for arm 41 at x\nMEASURED phase work_s'),
        ('memory','lowest: 479481856','lowest: 67108863'),('memory','36 readings','35 readings'),('memory','36 readings','39 readings'),('memory',' 0 failed',' 1 failed'),('cards',C1,C1.replace('PASS','FAIL')),('cards',CARD,CARD.replace('read, 0 areas','read, 1 areas')),('cards',CARD,CARD.replace(': read, 0',': CANNOT BE READ, 0')),('cards',CARD+'\n',''),('cards',CARD,CARD+'\nSPEC-PROBE CARD plain-A x end: card 1 window layer 3 row 5 byte 7 differs from the host copy, 1 rows in all'),
        ('repeats',EQ,EQ.replace('192/192 PASS','90/192 FAIL')),('repeats',AG,AG.replace('step 0 (0 = none) EQUAL','step 5 (0 = none) DIFFERS')),('repeats',AG,AG.replace('191 of 191','190 of 191')),('repeats',PA,PA.replace('step 0 (0 = none) EQUAL','step 3 (0 = none) DIFFERS')),('replays',PB,PB.replace('plain-B','plain-C')),('replays',PA,PA.replace('16 of 16','15 of 16')),('replays',PA+'\n',''),
        ('own steps','arm repeats its timed words','arm LEAVES its timed words at 3 (5, timed 7)'),('own steps',OWN,'x'),('own steps','same steps as an earlier pass of this arm, replayed once; ',''),('whole','prefill comparison PASS','prefill comparison FAIL'),('whole','prefill comparison PASS','SPEC draft part FAIL: x'),('whole','\npeak memory C','\nCARD GUARD x\npeak memory C'),('drafts','NEAR TIE','JUMP'),('drafts','NEAR TIE','NOT REPRODUCED'),('drafts','token 16 plain','token 17 plain'),('drafts','MEASURED SPEC-TIE','x')):
        assert a in t,(rule,a); q=dict((x[0],x[1]) for x in read(t.replace(a,b,1))[0]); assert q[rule] is False,(rule,a,b); n+=1
    st=lambda x:{a:b for a,b,_ in read(x)[0]}; opened=lambda x:sorted(a for a,b in st(x).items() if b is None); failed=lambda x:sorted(a for a,b in st(x).items() if b is False)
    # (i) both draft passes write the words of plain: nothing is replayed (no real log yet)
    z=t.replace(LEFT,LEFT.replace('16/192 FAIL','192/192 PASS'))
    for l in (T1,T2,REP,PA,PB,OWN): assert z.count(l+'\n')==1,l; z=z.replace(l+'\n','')
    z=re.sub(r'^MEASURED SPEC-PROBE CARDS.*\n','',z,flags=re.M); assert opened(z)==['own steps','replays'] and not failed(z) and verdict(read(z)[0])=='OPEN',st(z)
    assert failed(z.replace('192/192 PASS','90/192 FAIL',1)) and verdict(read(z.replace('192/192 PASS','90/192 FAIL',1))[0])=='FAIL'
    q=t.replace(PA+'\n','').replace(PB+'\n',''); assert 'replays' in failed(q),'other word without a replay'
    # (ii) the second draft pass cut its steps differently: its replay has a partner for 5 of 9 steps (no real log yet)
    part=f'MEASURED SPEC-PROBE dspark-lazy-prune-replay {AT}: 5 of 9 steps compared with dspark-lazy-prune-replay, first difference in step 0 (0 = none) EQUAL'
    y=t.replace(OWN,OWN+'\n'+part+'\n'+CARD).replace(T2,T1+'\n'+REP); assert opened(y)==['own steps'] and not failed(y) and verdict(read(y)[0])=='OPEN',st(y)
    assert '5 of 9 steps' in dict((a,x) for a,_,x in read(y)[0])['own steps'] and '4 steps' in dict((a,x) for a,_,x in read(y)[0])['own steps']
    w=y.replace(part,part.replace('step 0 (0 = none) EQUAL','step 4 (0 = none) DIFFERS')); assert w!=y and {'own steps','repeats'}<=set(failed(w)) and verdict(read(w)[0])=='FAIL',st(w)
    y2=y.replace(part,OWN); assert opened(y2)==['own steps'] and not failed(y2),st(y2); assert verdict(read(t)[0])=='PASS'; n+=6
    assert not any(x[1] for x in read('')[0]) and verdict(read('')[0])=='FAIL' and not start('')[0]; print(f'PASS r2_read: {n} cases, text = real log')
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['test']: test(); sys.exit()
    if a==['start']: ok,s=start(sys.stdin.read()); print('START LINE','PASS' if ok else 'FAIL',s); sys.exit(not ok)
    if len(a)!=1: sys.exit(__doc__)
    r,told=read(open(a[0],errors='replace').read())
    for n,ok,x in r: print('OPEN' if ok is None else 'PASS' if ok else 'FAIL',n,x)
    print('\n'.join(told)); print('NO SPEED LEVEL: the probe ran.'); v=verdict(r)
    print('RESULT',{'PASS':'PASS: the default works at this place of a real tail on a built state','FAIL':'FAIL','OPEN':'OPEN: what was compared holds, not shown: '+', '.join(x[0] for x in r if x[1] is None)}[v]); sys.exit({'PASS':0,'FAIL':1,'OPEN':3}[v])
