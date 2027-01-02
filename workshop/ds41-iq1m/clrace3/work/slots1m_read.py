"""slots1m_read.py LOG | test : reading rules of slots1m.sh, fixed on 26 Dec 2026 before the run. Exit 1 = refuted or incomplete.
CORRECT: the steps of the 36-slot arm and of the 64-slot arm, each repeated with 36 and with 64 slots, give every logit row bit for bit; behind each of the five passes the cards hold what the host holds; the words of all
 passes are equal. The drafter plans by measured times, so two passes may cut their steps differently: only then may words differ, with NEAR TIE, or JUMP while both bit comparisons pass (rule of draft1m). Same steps, other words = refuted.
ACTIVE: 64 slots on every card in every arm, the 36-slot arm filled exactly 36, the 64-slot arm exactly 64, no lent slot; csarows and p8 on all cards.
KEPT needs also: fewer RAM experts and less wait per step in both pairs (passes 1 and 2, 4 and 3), and per step, at the same mix of rows, at least 0.9 ms saved (half of the low forecast).
FORECAST p12k: 30.3 -> 20.0 RAM experts per step, 1.8 to 2.5 ms per step (SIMULATED counts x MEASURED cost, slots1m_run.py). ASSUMPTION: the experts of this text at 1M are those recorded at 12K. ROUTES line: counts more than 20 %
 away from the forecast = the assumption does not hold; it changes no verdict. p12k is the FAVOURABLE case: over the four long texts the forecast is only 0.3 to 0.5 ms.
SMALLER SLOTS (b) are worth building only at 1.0 ms or more here (order of the coordinator). p1m and m1m are a real tail on a built state; m1m is reported, never judged. MEMORY at the end is what the driver counts."""
import re,sys
A,B='dspark-lazy-prune-new-s36','dspark-lazy-prune-new-s64'; FAR='1047744'; T='p1m@'+FAR; FC={A:30.33,B:19.99}
def read(t):
    bad=[];out=[]
    runs=[(a,p,int(n),int(s),float(m)) for a,p,n,s,m in re.findall(r'MEASURED SPEC (\S+) (\S+@\d+) prompt=\d+ tokens=(\d+) steps=(\d+) .*?ms/token=([\d.]+) tok/s=',t)]
    far=[r for r in runs if r[1]==T]
    if [r[0] for r in far]!=['plain',A,B,B,A]: bad.append(f'passes: {[r[0] for r in far]}')
    bits=0
    for x in(A,B):
        b=re.findall(rf'MEASURED SPEC-SLOTBITS steps-of-{x} {T}: with 36 and with 64 slots, (\d+) of (\d+) logit rows compared, first other bits at (\d+) .*? (PASS|FAIL)',t); ok=len(b)==1 and b[0][3]=='PASS' and b[0][0]==b[0][1] and int(b[0][0])>0; bits+=ok
        out.append(f'steps of {x[-3:]}: '+(f'{b[0][0]} of {b[0][1]} logit rows, '+('all bit-equal' if ok else f'DIFFER, first {b[0][2]}') if b else 'NOT COMPARED'))
    if bits!=2: bad.append('logits with 36 and 64 slots not proved equal')
    w=re.findall(rf'MEASURED SPEC-SLOTWORDS (\S+) against \S+ {T} equal=(\d+)/(\d+), steps up to there [^:]*: (PASS|OTHER WORD|FAIL)',t); out.append('words against the first 36-slot pass: '+', '.join(f'{x[0][-3:]} {x[1]}/{x[2]} {x[3]}' for x in w))
    if len(w)!=3 or any(x[3]=='FAIL' for x in w): bad.append('words of the arms not equal at equal steps, or not compared')
    tie=re.findall(rf'MEASURED SPEC-SLOTTIE (\S+) against \S+ {T} token (\d+) \S+ and \S+: (NEAR TIE|JUMP|NOT REPRODUCED)',t); out+=[f'{x[0][-3:]} first other word at {x[1]}: {x[2]}' for x in tie]
    if len(tie)!=sum(x[3]=='OTHER WORD' for x in w) or any(x[2]=='NOT REPRODUCED' or x[2]=='JUMP' and bits!=2 for x in tie): bad.append('another word without explanation')
    c=re.findall(rf'MEASURED SPEC-CARDS \S+ {T}: \d+ areas differ .*? (PASS|FAIL)',t); out.append(f'cards against host: {c.count("PASS")} of {len(c)} passes equal')
    if c!=['PASS']*5: bad.append('cards against host')
    s=re.findall(rf'MEASURED SPEC-SLOTS (\S+) {T}: usable (\d+) per card of (\d+ \d+ \d+) in card memory, filled at the end (\d+ \d+ \d+), lent (\d+)',t); out.append('slots usable/filled: '+', '.join(f'{x[1]}/{x[3]}' for x in s))
    if [x[1] for x in s]!=['36','36','64','64','36'] or any(x[2]!='64 64 64' or x[3]!=' '.join([x[1]]*3) or x[4]!='0' for x in s): bad.append('the number of slots was not what the arm says')
    for r in range(3):
        if not re.search(rf'CSAROWS active card={r}',t) or not re.search(rf'DENSEP8 active card={r} rows=3\b',t): bad.append(f'new kernels not active on card {r}')
    if re.search(rf'SPEC LONG no time[^\n]*{T}',t): bad.append('something of p1m found no time')
    def steps(name): # passes of one text in order: [[(arm, [(rows, target ms, wall ms, ram, wait ms)])]]
        o=[]
        for a,i,m,wl,tg,ram,q in re.findall(rf'SPEC STEP (\S+) {name} s=(\d+) rows=(\d) keep=\d+ wall=([\d.]+)ms target=([\d.]+)ms .*? ram=(\d+) ram_wait=(\d+)us',t):
            if i=='1': o.append((a,[]))
            o[-1][1].append((int(m),float(tg),float(wl),int(ram),int(q)/1e3))
        return o
    mean=lambda v:sum(v)/len(v)
    def mix(a,b): # ms per step saved at the same mix of rows: mean per row count, weighted by the steps of both arms
        d=n=0
        for m in range(1,7):
            x=[s[1] for s in a if s[0]==m]; y=[s[1] for s in b if s[0]==m]
            if len(x)>2 and len(y)>2: d+=(mean(x)-mean(y))*(len(x)+len(y)); n+=len(x)+len(y)
        return d/n if n else None
    def table(name,runs):
        z=steps(name)
        for (a,v),r in zip(z,runs): out.append(f'{r[1].split("@")[0]} {a.replace("dspark-lazy-prune-new-","")}: {1000/r[4]:.1f} tok/s, {r[2]/r[3]:.2f} words per step, step {mean([x[2] for x in v]):.2f} ms, RAM experts {mean([x[3] for x in v]):.2f}, wait {mean([x[4] for x in v]):.2f} ms = {100*sum(x[4] for x in v)/sum(x[2] for x in v):.0f} %')
        return z
    z=table(T,far); save=None
    if [x[0] for x in z]!=['plain',A,B,B,A]: bad.append('no step lines of every pass')
    elif len(far)==5:
        for k in(3,4):
            p=[mean([x[k] for x in z[i][1]]) for i in(1,2,4,3)]
            if not(p[1]<p[0] and p[3]<p[2]): bad.append(('RAM experts','wait')[k-3]+' per step not lower in both pairs')
        a,b=z[1][1]+z[4][1],z[2][1]+z[3][1]; save=mix(a,b); one=[mix(z[1][1],z[2][1]),mix(z[4][1],z[3][1])]
        ms=lambda n:sum(r[2]*r[4] for r in far if r[0]==n)/sum(r[2] for r in far if r[0]==n); out.append(f'WRITING at {FAR}: 36 slots {1000/ms(A):.1f} tok/s, 64 slots {1000/ms(B):.1f} tok/s: {100*(ms(A)/ms(B)-1):+.1f} %')
        if save is None: bad.append('too few steps with equal rows')
        else:
            out.append(f'SAVED at the same mix of rows: {save:.2f} ms per step (pairs '+', '.join('-' if x is None else f'{x:.2f}' for x in one)+'), forecast 1.8 to 2.5')
            if save<.9: bad.append(f'saved {save:.2f} ms per step, less than 0.9')
        n={k:mean([x[3] for x in v]) for k,v in((A,a),(B,b))}; off=max(abs(n[k]/FC[k]-1) for k in n); out.append(f'ROUTES: {n[A]:.1f} -> {n[B]:.1f} RAM experts per step, forecast 30.3 -> 20.0: '+('the experts recorded at 12K hold at 1M' if off<=.2 else 'MORE THAN 20 % OFF, the assumption does not hold'))
        out.append('SMALLER SLOTS (b): '+('worth building' if save is not None and save>=1. and not bad else 'not worth building'))
    m=[r for r in runs if r[1]=='m1m@'+FAR]
    if m:
        y=dict(table('m1m@'+FAR,m)); x=mix(y[A],y[B]) if A in y and B in y else None; out.append('m1m (man pages, not judged): '+('not complete' if x is None else f'saved {x:.2f} ms per step'))
    else: out.append('m1m found no time: p12k is the favourable case, nothing is measured for ordinary long texts')
    mem=re.findall(r'MEASURED SPEC-MEMORY (\S+) card (\d): used (\d+) of \d+ bytes, big block (\d+) \(handed out (\d+)\), beside it (-?\d+), left under 31.5 GiB (-?\d+)',t); last={x[1]:x for x in mem}
    for r in '012':
        if r not in last: bad.append(f'no memory reading of card {r}'); continue
        x=last[r]; slot=4546560 if r!='1' else 2273280; out.append(f'MEMORY card {r} ({x[0]}): in use {int(x[2])/1e6:.0f} MB, beside the big block {int(x[5])/1e6:.0f} MB (900 booked), left under 31.5 GiB {int(x[6])/1e6:.0f} MB = {max(0,int(x[6]))//slot} more full slots')
        if int(x[6])<0: bad.append(f'card {r} over 31.5 GiB')
    return out,bad
def test():
    def log(gain=2.,bit='PASS',word='PASS',tie='',card='PASS',fill=64,ram=20,mem=300000000,wait=4.7,no='',extra=True,steps=87):
        t=''.join(f'CSAROWS active card={r} kernel=x\nDENSEP8 active card={r} rows=3\n' for r in range(3))
        for a,n in(('plain',36),(A,36),(B,64),(B,64),(A,36)):
            ms=30-(gain if a==B else 0); k=ram if a==B else 30; q=wait if a==B else 7.
            t+=''.join(f'SPEC STEP {a} {T} s={i} rows={1+i%3} keep=2 wall={ms}ms target={ms-.5}ms eng=0.1ms(x) ram={k} ram_wait={int(q*1000)}us drafted=1\n' for i in range(1,steps+1))+f'MEASURED SPEC {a} {T} prompt=1 tokens=191 steps={steps} raw=4 tok/step=2.0 ms/token={ms*steps/191:.3f} tok/s=1 x\nMEASURED SPEC-SLOTS {a} {T}: usable {n} per card of 64 64 64 in card memory, filled at the end {" ".join([str(fill if n==64 else 36)]*3)}, lent 0\nMEASURED SPEC-CARDS {a} {T}: 0 areas differ behind the last step at 1, 9 ms {card}\n'
        for a in(A,B): t+=f'MEASURED SPEC-SLOTBITS steps-of-{a} {T}: with 36 and with 64 slots, 190 of 190 logit rows compared, first other bits at 0 (0 = none) {bit}\n'
        for a in(B,B,A): t+=f'MEASURED SPEC-SLOTWORDS {a} against {A} {T} equal=191/191, steps up to there the same: {word}\n'
        if tie: t+=''.join(f'MEASURED SPEC-SLOTTIE {a} against {A} {T} token 46 1 and 2: {tie} | x\n' for a in(B,B,A))
        t+=''.join(f'MEASURED SPEC-MEMORY p1m@{FAR} card {r}: used {33822867456-mem} of 34342961152 bytes, big block 32908000000 (handed out 1), beside it 500000000, left under 31.5 GiB {mem}\n' for r in range(3))
        return t+no
    r=lambda **k: read(log(**k))[1]; o=lambda **k:'\n'.join(read(log(**k))[0])
    assert not r(),r(); assert 'saved' not in r() and 'SMALLER SLOTS (b): worth' in o() and '65 more full slots' in o() and 'hold at 1M' in o() and 'SAVED at the same mix of rows: 2.00' in o()
    assert not r(gain=.95) and '(b): not worth' in o(gain=.95) and not r(ram=28) and 'does not hold' in o(ram=28)
    assert not r(word='OTHER WORD',tie='NEAR TIE') and not r(word='OTHER WORD',tie='JUMP')
    for k in(dict(gain=.8),dict(gain=-1),dict(bit='FAIL'),dict(word='FAIL'),dict(word='OTHER WORD'),dict(word='OTHER WORD',tie='NOT REPRODUCED'),dict(bit='FAIL',word='OTHER WORD',tie='JUMP'),dict(card='FAIL'),dict(fill=36),dict(ram=31),dict(wait=7.1),dict(mem=-5),dict(no=f'SPEC LONG no time for arm 141 at {T}\n')): assert r(**k),k
    x=log(); assert read(x.replace('SPEC-MEMORY','x'))[1] and read(x.replace(f'MEASURED SPEC {B} ','x',1))[1] and read(x.replace('CSAROWS active card=2','x'))[1] and read('')[1]; print('PASS reader test')
if __name__=='__main__':
    if sys.argv[1]=='test': test(); sys.exit()
    o,b=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(o)); print('REFUTED OR INCOMPLETE: '+'; '.join(b) if b else 'KEPT: ALL RULES HOLD'); sys.exit(bool(b))
