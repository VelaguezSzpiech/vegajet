"""pick.py LOG | --test : the novel side of the 1M scoreboard from words.sh 1mn. RULE, fixed on 26 Dec before the run (coordinator):
candidates in the fixed order ORDER; the first two whose PLAIN pass repeats under 10 % of its 8-word pieces are taken, whatever their speed. pn1m@1047744 heads the list, it was measured in words1m (plain 1 %) and is not run again.
Fewer than two clean in the whole list = the novel side has the one place pn1m@1047744. A candidate that was not measured (time, heat, broken lines) before two are found = OPEN, exit 3: later ones may not jump the queue. Every measured one is printed, also the rejected."""
import sys
from words import read,share,show,LIMIT
ORDER=['pn1m@1048064','u1@1047692','c1@1047744','u2@1047850','c2@1047744','c3@1047744']; HEAD='pn1m@1047744'
def pick(text):
    got={}
    for arm,place,w,s,ok in read(text):
        if arm=='plain' and ok and place not in got and len(w)==192: got[place]=share(w)
    took=[HEAD]
    for p in ORDER:
        if len(took)==2: break
        if p not in got: return took,'OPEN: '+p+' was not measured'
        if got[p]<LIMIT: took.append(p)
    return took,'two places' if len(took)==2 else 'one place, no candidate is clean'
def test():
    a=list(range(300,492)); b=(a[:40]+[7,8,9,10,11,12,13,14,15]*20)[:192]
    def log(d,cut=()):
        r=''
        for p,w in d: r+=''.join(f'SPEC STEP plain {p} s={i+1} rows=1 keep=1 wall=14.00ms target=1ms\n' for i in range(191-(p in cut)))+f'SPEC WORDS plain {p} n=192 '+' '.join(map(str,w))+'\n'
        return r
    f=lambda ws,**k:pick(log(list(zip(ORDER,ws)),**k))
    assert f([a]*6)==([HEAD,ORDER[0]],'two places') and f([b,b,a,a,a,a])[0]==[HEAD,ORDER[2]] and f([b]*6)==([HEAD],'one place, no candidate is clean')
    assert f([b]*5)[1].startswith('OPEN') and f([b,a,a],cut=(ORDER[1],))[1]=='OPEN: '+ORDER[1]+' was not measured' and f([])[1].startswith('OPEN')
    assert pick(log([(ORDER[1],a),(ORDER[0],b)]))[0]==[HEAD,ORDER[1]]   # order of the list, not of the log
    print('pick.py: own test PASS')
if __name__=='__main__':
    if sys.argv[1:]==['--test']: test(); sys.exit()
    t=open(sys.argv[1],errors='replace').read(); bad=show(sys.argv[1],t); took,why=pick(t); print('CHOSEN for the novel side:',' and '.join(took),'|',why); sys.exit(3 if why.startswith('OPEN') else bad)
