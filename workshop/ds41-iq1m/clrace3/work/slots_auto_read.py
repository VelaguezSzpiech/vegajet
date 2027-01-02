"""slots_auto_read.py prose|man LOG | test : reading rules of slots_auto.sh, fixed on 26 Dec 2026 before the run (coordinator: p1m decides, the man pages only must not get slower; before that the rule had asked 1 ms of both texts).
BOTH: own steps of the 64-slot and of the 188-slot arm, each repeated with both numbers, every logit row bit-equal; cards = host behind each of the five passes; words equal, or another word only at differently cut steps, as NEAR TIE,
 or as JUMP while both bit comparisons pass (rule and limit of slots-1m). 188 slots per card in card memory in every arm, 64 full ones and 124 of 2,498,560 bytes, the 64-slot arm filled exactly 64, the other more than 64, none lent. LOWEST free memory of the whole run at least 64 MiB.
PROSE p1m (a real tail on a built state), arms 64 188 188 64: at least 1.0 ms per step saved at the same mix of rows, both pairs above 0, fewer RAM experts and less wait in both pairs. FORECAST 1.93 to 2.36 ms (split_forecast.log).
MAN m1m, arms 188 64 64 188: at most 0.2 ms per step lost at the same mix of rows. Reported in both, not judged: the steps that begin at answer word 100 or later (a pass has only 80 to 92 steps, so 'from 100 on' can only mean words)."""
import re,sys
A,B='dspark-lazy-prune-new-s64','dspark-lazy-prune-new-s188'; FLOOR=64<<20
mean=lambda v:sum(v)/len(v)
def mix(a,b): # ms per step saved at the same mix of rows
    d=n=0
    for m in range(1,7):
        x=[s[1] for s in a if s[0]==m]; y=[s[1] for s in b if s[0]==m]
        if len(x)>2 and len(y)>2: d+=(mean(x)-mean(y))*(len(x)+len(y)); n+=len(x)+len(y)
    return d/n if n else None
f=lambda x:'-' if x is None else f'{x:.2f}'
def read(kind,t):
    T={'prose':'p1m','man':'m1m'}[kind]+'@1047744'; order=['plain']+([A,B,B,A] if kind=='prose' else [B,A,A,B]); bad=[];out=[]; short=lambda n:n.split('-')[-1]
    far=[(a,int(n),int(s),float(m)) for a,p,n,s,m in re.findall(r'MEASURED SPEC (\S+) (\S+@\d+) prompt=\d+ tokens=(\d+) steps=(\d+) .*?ms/token=([\d.]+) tok/s=',t) if p==T]
    if [r[0] for r in far]!=order: bad.append(f'passes: {[r[0] for r in far]}')
    bits=0
    for x in(A,B):
        b=re.findall(rf'MEASURED SPEC-SLOTBITS steps-of-{x} {T}: with 64 and with 188 slots, (\d+) of (\d+) logit rows compared, first other bits at (\d+) .*? (PASS|FAIL)',t); ok=len(b)==1 and b[0][3]=='PASS' and b[0][0]==b[0][1] and int(b[0][0])>0; bits+=ok
        out.append(f'steps of {short(x)}: '+(f'{b[0][0]} of {b[0][1]} logit rows, '+('all bit-equal' if ok else f'DIFFER, first {b[0][2]}') if b else 'NOT COMPARED'))
    if bits!=2: bad.append('logits with 64 and 188 slots not proved equal')
    w=re.findall(rf'MEASURED SPEC-SLOTWORDS (\S+) against \S+ {T} equal=(\d+)/(\d+), steps up to there [^:]*: (PASS|OTHER WORD|FAIL)',t); out.append('words against the first 64-slot pass: '+', '.join(f'{short(x[0])} {x[1]}/{x[2]} {x[3]}' for x in w))
    if len(w)!=3 or any(x[3]=='FAIL' for x in w): bad.append('words of the arms not equal at equal steps, or not compared')
    tie=re.findall(rf'MEASURED SPEC-SLOTTIE (\S+) against \S+ {T} token (\d+) \S+ and \S+: (NEAR TIE|JUMP|NOT REPRODUCED)',t); out+=[f'{short(x[0])} first other word at {x[1]}: {x[2]}' for x in tie]
    if len(tie)!=sum(x[3]=='OTHER WORD' for x in w) or any(x[2]=='NOT REPRODUCED' or x[2]=='JUMP' and bits!=2 for x in tie): bad.append('another word without explanation')
    c=re.findall(rf'MEASURED SPEC-CARDS \S+ {T}: \d+ areas differ .*? (PASS|FAIL)',t); out.append(f'cards against host: {c.count("PASS")} of {len(c)} passes equal')
    if c!=['PASS']*5: bad.append('cards against host')
    s=re.findall(rf'MEASURED SPEC-SLOTS \S+ {T}: usable (\d+) per card of (\d+ \d+ \d+) in card memory, filled at the end (\d+) (\d+) (\d+), lent (\d+)',t); out.append('slots usable/filled: '+', '.join(f'{x[0]}/{x[2]} {x[3]} {x[4]}' for x in s))
    need=['64','64','188','188','64'] if kind=='prose' else ['188','188','64','64','188']
    if [x[0] for x in s]!=need or any(x[1]!='188 188 188' or x[5]!='0' for x in s) or any(not(int(y)==64 if x[0]=='64' else k==0 or 64<int(y)<=188) for k,x in enumerate(s) for y in x[2:5]): bad.append('the number of slots was not what the arm says')
    for r in range(3):
        if not re.search(rf'CSAROWS active card={r}',t) or not re.search(rf'DENSEP8 active card={r} rows=3\b',t): bad.append(f'new kernels not active on card {r}')
    if 'DERIVED two sizes of slots: 64 of 4546560 bytes and 124 of 2498560 bytes' not in t: bad.append('not the two sizes that were ordered')
    if re.search(rf'SPEC LONG no time[^\n]*{T}',t): bad.append('something found no time')
    z=[]
    for a,i,m,k,tg,ram,q in re.findall(rf'SPEC STEP (\S+) {T} s=(\d+) rows=(\d) keep=(\d+) wall=[\d.]+ms target=([\d.]+)ms .*? ram=(\d+) ram_wait=(\d+)us',t):
        if i=='1': z.append((a,[])); word=0
        z[-1][1].append((int(m),float(tg),int(ram),int(q)/1e3,word)); word+=int(k)
    if [x[0] for x in z]!=order or len(far)!=5: bad.append('no step lines of every pass')
    else:
        for (a,v),r in zip(z,far): out.append(f'{T[:3]} {short(a)}: {1000/r[3]:.1f} tok/s, {r[1]/r[2]:.2f} words per step, target {mean([x[1] for x in v]):.2f} ms, RAM experts {mean([x[2] for x in v]):.2f}, wait {mean([x[3] for x in v]):.2f} ms')
        ia=[i for i in range(1,5) if z[i][0]==A]; ib=[i for i in range(1,5) if z[i][0]==B]; pairs=list(zip(ia,ib))
        one=[mix(z[i][1],z[j][1]) for i,j in pairs]; a=sum((z[i][1] for i in ia),[]); b=sum((z[i][1] for i in ib),[]); save=mix(a,b); ms=lambda n:sum(r[1]*r[3] for r in far if r[0]==n)/sum(r[1] for r in far if r[0]==n)
        out.append(f'WRITING at 1047744: 64 slots {1000/ms(A):.1f} tok/s, 188 slots {1000/ms(B):.1f} tok/s: {100*(ms(A)/ms(B)-1):+.1f} %')
        out.append(f'SAVED at the same mix of rows: {f(save)} ms per step (pairs {f(one[0])}, {f(one[1])})'+(', forecast 1.93 to 2.36' if kind=='prose' else ''))
        late=lambda v:[x for x in v if x[4]>=100]; la,lb=late(a),late(b)
        if la and lb: out.append(f'FROM WORD 100 ON (not judged): {f(mix(la,lb))} ms per step saved, RAM experts {mean([x[2] for x in la]):.1f} -> {mean([x[2] for x in lb]):.1f}, {len(la)} and {len(lb)} steps')
        if save is None: bad.append('too few steps with equal rows')
        elif kind=='prose':
            if save<1.: bad.append(f'saved {save:.2f} ms per step, less than 1.0')
            if any(x is None or x<=0 for x in one): bad.append('a pair is not positive')
            for k,n in((2,'RAM experts'),(3,'wait')):
                if any(mean([x[k] for x in z[j][1]])>=mean([x[k] for x in z[i][1]]) for i,j in pairs): bad.append(n+' per step not lower in both pairs')
        elif save<-.2: bad.append(f'{-save:.2f} ms per step slower, more than 0.2')
    m=re.findall(r'MEASURED SPEC-MEMORY lowest: (-?\d+) bytes left under 31.5 GiB, card (\d) at (\S+), (\d+) readings, (\d+) failed',t)
    if len(m)!=1 or int(m[0][4]) or int(m[0][3])<21: bad.append('lowest free memory not read at every place')
    else: out.append(f'LOWEST free memory: {int(m[0][0])/1e6:.1f} MB, card {m[0][1]} at {m[0][2]}, limit {FLOOR/1e6:.1f}')
    if m and int(m[0][0])<FLOOR: bad.append('less than 64 MiB free')
    return out,bad
def test():
    def log(kind='prose',gain=2.,second=None,bit='PASS',word='PASS',tie='',card='PASS',fill=188,ram=8,wait=2.,left=74000000,nread=21,fail=0,no='',have=188):
        T={'prose':'p1m','man':'m1m'}[kind]+'@1047744'; o=['plain']+([A,B,B,A] if kind=='prose' else [B,A,A,B]); t='DERIVED two sizes of slots: 64 of 4546560 bytes and 124 of 2498560 bytes on cards 0 and 2\n'+''.join(f'CSAROWS active card={r} kernel=x\nDENSEP8 active card={r} rows=3\n' for r in range(3)); g=[gain,gain if second is None else second]
        for k,a in enumerate(o):
            new=a==B; n=188 if new or k==0 and kind=='man' else 64; ms=30-(g.pop(0) if new else 0); h=fill if n==188 else 64
            t+=''.join(f'SPEC STEP {a} {T} s={i} rows={1+i%3} keep=2 wall={ms+1}ms target={ms}ms eng=0.1ms(x) ram={ram if new else 16} ram_wait={int(1000*(wait if new else 4))}us drafted=1\n' for i in range(1,91))
            t+=f'MEASURED SPEC {a} {T} prompt=1 tokens=180 steps=90 raw=4 tok/step=2.0 ms/token={ms/2:.3f} tok/s=1 x\nMEASURED SPEC-SLOTS {a} {T}: usable {n} per card of {have} {have} {have} in card memory, filled at the end {h} {h} {h}, lent 0\nMEASURED SPEC-CARDS {a} {T}: 0 areas differ behind the last step at 9, 1 ms {card}\n'
        for a in(A,B): t+=f'MEASURED SPEC-SLOTBITS steps-of-{a} {T}: with 64 and with 188 slots, 190 of 190 logit rows compared, first other bits at 0 (0 = none) {bit}\n'
        for a in(B,B,A): t+=f'MEASURED SPEC-SLOTWORDS {a} against {A} {T} equal=191/191, steps up to there the same: {word}\n'+(f'MEASURED SPEC-SLOTTIE {a} against {A} {T} token 46 1 and 2: {tie} | x\n' if tie else '')
        return t+f'MEASURED SPEC-MEMORY lowest: {left} bytes left under 31.5 GiB, card 0 at x, {nread} readings, {fail} failed, limit 67108864: PASS\n'+no
    r=lambda k='prose',**a: read(k,log(k,**a))[1]; o=lambda k='prose',**a:'\n'.join(read(k,log(k,**a))[0])
    assert not r(),r(); assert not r('man',gain=0),r('man',gain=0); assert 'mix of rows: 2.00 ms per step (pairs 2.00, 2.00), forecast' in o() and 'FROM WORD 100 ON (not judged): 2.00' in o()
    assert not r('man',gain=-.15) and not r('man',ram=20,wait=5) and not r(word='OTHER WORD',tie='NEAR TIE') and not r(word='OTHER WORD',tie='JUMP') and not r('man',fill=90)
    for k in('prose','man'):
        for a in(dict(bit='FAIL'),dict(word='FAIL'),dict(word='OTHER WORD'),dict(word='OTHER WORD',tie='NOT REPRODUCED'),dict(bit='FAIL',word='OTHER WORD',tie='JUMP'),dict(card='FAIL'),dict(fill=64),dict(have=187),dict(left=67108863),dict(left=-5),dict(fail=1),dict(nread=3),dict(no=f'SPEC LONG no time for arm 141 at {"p1m" if k=="prose" else "m1m"}@1047744\n')): assert r(k,**a),(k,a)
    for a in(dict(gain=.95),dict(gain=5,second=-.1),dict(ram=17),dict(wait=4.1)): assert r(**a),a
    assert r('man',gain=-.25) and read('prose',log('man'))[1] and read('man','')[1] and read('prose',log().replace(f'MEASURED SPEC {B} ','x',1))[1] and read('prose',log().replace('CSAROWS active card=2','x'))[1] and read('prose',log().replace('124 of','0 of'))[1]; print('PASS reader test')
if __name__=='__main__':
    if sys.argv[1]=='test': test(); sys.exit()
    o,b=read(sys.argv[1],open(sys.argv[2],errors='replace').read()); print('\n'.join(o)); print('REFUTED OR INCOMPLETE: '+'; '.join(b) if b else 'KEPT: ALL RULES HOLD'); sys.exit(bool(b))
