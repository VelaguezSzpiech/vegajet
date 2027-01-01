"""hostcpus_read.py LOG TRACE | --test : card check of iq1m/host-cpus in the merge (look.sh with BUILD=merge4d). Rule fixed by the coordinator on 26 Dec, before the run:
 in the passes with counters 0 late waits over 100 us on the 144 Hz grid AND the field cpus= of every SPEC LOOK line never shows an excluded processor.
How it is read, also written before the run:
 cpus   "SPEC CPUS ... may run on A, not on B" stands in front of the first pass and names B; no thread "not possible". Every SPEC LOOK line behind it: 40 waits, none lost, 40 processors, none of them in the B that holds there,
        and the processor on which the display card's interrupt rose in that step lies in B (an interrupt that moved during a pass fails). As many SPEC LOOK as SPEC STEP lines, both texts, three drafted passes each.
 late   lateness is only known in stamped passes (look.py: late(), grid()). None at all: PASS. 20 or more in a text and on the grid: FAIL. 20 or more and grid REFUTED: PASS, not this cause. Anything else, 1 to 19 above all: OPEN,
        too few to tell a grid. Gaps over 100 us of the other passes are told.
 Note   0 late waits alone prove little: in look1m the text pn1m had none either, the host thread was never on processor 15 there. The first half of the rule is the one that shows the repair."""
import sys,re,importlib.util,collections
sys.dont_write_bytecode=True
D='/srv/dev/projects/ds41-iq1m/clprefill/work/steptrace/'
def look(): s=importlib.util.spec_from_file_location('look',D+'look.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def cpus(s): return {i for x in s.split(',') for a,_,b in [x.partition('-')] for i in range(int(a),int(b or a)+1)} if re.fullmatch(r'[\d,-]+',s) else set()
def where(lines):   # first half of the rule: (ok, what was seen)
    out=None; bad=collections.Counter(); n=steps=0; arms=collections.Counter(); used=collections.Counter()
    for l in lines:
        if l.startswith('SPEC CPUS '):
            m=re.search(r'may run on ([\d,-]+) \(\d+ of \d+\), not on ([\d,-]+): .*, (\d+) not possible',l)
            if not m or m[3]!='0' or cpus(m[1])&cpus(m[2]): bad['line SPEC CPUS: '+l.strip()[:150]]+=1; out=None
            else: out=cpus(m[2])
        elif l.startswith('SPEC STEP '): steps+=1
        elif l.startswith('SPEC LOOK host thread '):
            m=re.search(r'may run on processors ([\d,]+)',l)
            if out is None or not m or cpus(m[1])&out: bad['the host thread may run on an excluded processor, or none is excluded']+=1
        elif l.startswith('SPEC LOOK ') and ' waits=' in l:
            n+=1; m=re.match(r'SPEC LOOK (\S+) (\S+) s=(\d+) waits=(\d+) lost=(\d+) .* cpus=(\S+) .*screen=(-?\d+)@(-?\d+)',l)
            if not m: bad['SPEC LOOK line not readable']+=1; continue
            if m[3]=='1': arms[m[2]]+=1
            at=[(int(a),int(b),int(c)) for a,b,c in re.findall(r'(\d+)-(\d+):(\d+)',m[6])]
            if (m[4],m[5])!=('40','0') or sum(b-a+1 for a,b,_ in at)!=40: bad['a step without 40 waits']+=1
            for a,b,c in at: used[c]+=b-a+1
            if out is None: bad['no excluded processor known']+=1; continue
            if any(c in out for *_,c in at): bad['wait on an excluded processor']+=1
            if int(m[8])>=0 and int(m[8]) not in out: bad['display interrupt on a processor that is not excluded']+=1
    if not n or n!=steps: bad[f'{n} SPEC LOOK lines, {steps} SPEC STEP lines']+=1
    if len(arms)!=2 or min(arms.values(),default=0)<3: bad[f'texts and passes {dict(arms)}']+=1
    return not bad,f'{n} steps, excluded {sorted(out or [])}, waits by processor {dict(sorted(used.items()))}'+''.join(f'; {k}: {v}' for k,v in bad.items())
def late(K,S):   # second half: S = steps of the trace
    Q=collections.defaultdict(list); T={x['text'] for x in S}
    for x in S: Q[x['text']]+=[k[2] for k in K.late(x)[0]]
    n=sum(map(len,Q.values())); g,a,_=K.grid(Q); r='FAIL' if len(T)!=2 else 'PASS' if not n else 'FAIL' if g=='CONFIRMED' else 'PASS' if g=='REFUTED' and all(len(v)>=20 or not v for v in Q.values()) else 'OPEN'
    return r,f'late waits over 100 us {n} '+str({k:len(v) for k,v in Q.items()})+(f', grid {g} {a:.3f}' if n else '')+('' if len(T)==2 else f', stamped texts {sorted(T)}')
def main(log,trace):
    K=look(); R=K.reader(); L=open(log,errors='replace').read().splitlines(); S=list(R.load(open(trace).read().splitlines(),R.fields())[0].values()); ok,a=where(L); r,b=late(K,S)
    if 'prefill comparison PASS ' not in L: ok=False; a+='; the program did not end with prefill comparison PASS'
    print(('PASS' if ok else 'FAIL')+' cpus: '+a); print(r+' late: '+b); g=[(p[1],p[0],sum(len(x['over']) for x in p[2].values())) for p in K.parse(L)] if ok else []; print('TOLD gaps over 100 us by pass:',g)
    v='FAIL' if not ok or r=='FAIL' else r; print('RESULT '+v); return v
def test():
    K=look(); R=K.reader(); P='/srv/dev/projects/ds41-iq1m/clprefill/work/cards/look1m.log'; TR='/srv/dev-bulk/builds/ds41-iq1m-clprefill/steptrace/look1m.tsv'
    L=open(P,errors='replace').read().splitlines(); S=list(R.load(open(TR).read().splitlines(),R.fields())[0].values()); ok,a=where(L); assert not ok and 'none is excluded' in a,a; r,b=late(K,S); assert r=='FAIL' and 'CONFIRMED' in b,b
    line='SPEC CPUS host threads: may run on 0-2,4-14,16-23 (22 of 24), not on 3,15: interrupt 138 of display card <pci-0c> goes to processor 15; 9 threads set, 0 with a set of their own left alone, 0 not possible'
    def move(l): # look1m as if the two processors had been left out
        if l.startswith('SPEC LOOK host thread'): return l.replace(',3,',',').replace(',15,',',')
        return re.sub(r'(cpus=)(\S+)',lambda m:m[1]+re.sub(r':(3|15)(?=,|$)',':4',m[2]),l) if l.startswith('SPEC LOOK ') else l
    G=[line]+[move(l) for l in L]; ok,a=where(G); assert ok,a; i=next(i for i,l in enumerate(G) if ' s=7 waits=' in l); n=0
    def sub(l,f): assert f(l)!=l; return G[:i]+[f(l)]+G[i+1:]
    for F in (sub(G[i],lambda l:re.sub(r'cpus=\S+','cpus=0-20:4,21-39:15',l)),sub(G[i],lambda l:re.sub(r'cpus=\S+','cpus=0-39:3',l)),sub(G[i],lambda l:re.sub(r'screen=\S+','screen=3@7',l)),sub(G[i],lambda l:l.replace('waits=40','waits=39')),G[:i]+G[i+1:],G[1:],G[1:]+[line],
              [line.replace('0 not possible','1 not possible')]+G[1:],['SPEC CPUS host threads: unchanged, 0-23: no interrupt of a display card found']+G[1:],G[:i]+[line.replace('3,15','2,14').replace('0-2,4-14,16-23','0-1,3-13,15-23')]+G[i:],[l for l in G if ' p1m@' not in l]):
        ok,a=where(F); assert not ok,a; n+=1
    none=lambda x:x['text'].startswith('pn1m'); A=[x for x in S if none(x)]; B=[dict(x,text='p1m') for x in A]; assert late(K,A+B)[0]=='PASS' and late(K,A)[0]=='FAIL'
    few=[]; c=0
    for x in S:
        if none(x): continue
        k=len(K.late(x)[0])
        if c+k<=19: few.append(x); c+=k
    assert 0<c<20 and late(K,A+few)[0]=='OPEN',c; print(f'hostcpus_read.py: own test PASS, {n} planted faults seen; look1m itself (before the repair) fails both halves')
if __name__=='__main__': test() if sys.argv[1:]==['--test'] else sys.exit(main(*sys.argv[1:3])!='PASS')
