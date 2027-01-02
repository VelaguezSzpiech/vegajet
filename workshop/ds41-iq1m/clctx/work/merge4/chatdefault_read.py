"""chatdefault_read.py LOG | test : card check of the default of --chat (merge4d). Fixed on 26 Dec before the run. No speed claim: the speed was decided by cs1_s36 to cs4_s36.
 functions  every rule of clrace3/work/ms1/r1_read.py (state check behind 1M, short chat again as before, lent slots back, at least 64 MiB of card memory free, memory read behind the margin check); a margin that is only OPEN is told
 default    the line SPEC STACK says 140 slots (48 + 92), slots, sizes and matrices "default"; all six answers with 140 usable slots per card, behind chat 2 at least nine tenths of them filled
 cpus       SPEC CPUS: the host threads may run on A, not on B, none "not possible"
 Told: speeds, lowest free memory."""
import re,sys,importlib.util
sys.dont_write_bytecode=True
P='/srv/dev/projects/ds41-iq1m/'
def r1(): s=importlib.util.spec_from_file_location('r1',P+'clrace3/work/ms1/r1_read.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def judge(t,R):
    v,told=R.read(t)[:2]; o=[(x[0],{True:'PASS',False:'FAIL'}.get(x[1],'OPEN'),'' if x[1] is True else str(x[2])[:200]) for x in v]
    s=re.findall(r'^SPEC STACK slots per card 140: 48 of 4546560 bytes and 92 of 2498560 bytes \(card 1: full ones\) \(default, two sizes default\); dense matrices p8 \(default\);',t,re.M)
    u=re.findall(r'^MEASURED SPEC-SLOTS chat(\d)-message(\d) chat: usable (\d+) per card of (\d+ \d+ \d+) in card memory, filled at the end (\d+) (\d+) (\d+)',t,re.M); f=[x for x in u if x[0]=='2']
    o.append(('default','PASS' if len(s)==1 and len(u)==6 and all(x[2]=='140' and x[3]=='140 140 140' for x in u) and len(f)==2 and all(int(y)>=126 for y in f[1][4:]) else 'FAIL',f'{len(s)} {[x[2:] for x in u]}'))
    c=re.findall(r'^SPEC CPUS .*$',t,re.M); m=re.search(r'may run on ([\d,-]+) \(\d+ of \d+\), not on ([\d,-]+): .*, 0 not possible',c[0]) if c else None; o.append(('cpus','PASS' if m and all('may run on' in x and ' 0 not possible' in x for x in c) else 'FAIL',str(c)[:300]))
    if 'CHAT PARTING places' not in t and 'MEASURED CHAT PARTING' in t: o.append(('margin memory','FAIL','a margin was measured, but no reading of the card memory was announced'))
    return ('FAIL' if any(x[1]=='FAIL' for x in o) else 'PASS'),o
def main(f):
    t=open(f,errors='replace').read(); v,o=judge(t,r1()); [print(b,a,'' if b=='PASS' and a not in('default','cpus') else c) for a,b,c in o]
    for m in re.findall(r'TABLE (chat \d+ message \d+) \| context (\d+) \|.*?([\d.]+) tok/s',t): print('TOLD',*m,'tok/s')
    print('TOLD lowest free',*re.findall(r'SPEC-MEMORY lowest: (-?\d+)',t)); print('RESULT',v); return v
def test():
    R=r1(); A=open(P+'clctx/work/cards/cs2_auto.log',errors='replace').read(); assert judge(A,R)[0]=='FAIL'
    G=A.replace('(named, two sizes named); dense matrices p8 (named)','(default, two sizes default); dense matrices p8 (default)'); G='SPEC CPUS host threads: may run on 0-2,4-8,12-14,16-20 (16 of 18), not on 3,15: interrupt 138 of display card <pci-09> goes to processor 15; 9 threads set, 0 with a set of their own left alone, 0 not possible\n'+G
    v,o=judge(G,R); assert v=='PASS',o; n=0
    for F in (G[G.index('\n')+1:],G.replace('0 not possible','2 not possible'),G.replace('dense matrices p8 (default)','dense matrices p8 (named)'),G.replace('usable 140','usable 99'),re.sub(r'lowest: \d+','lowest: 60000000',G),re.sub(r'(CHECK state of chat 2 .*): PASS',r'\1: FAIL',G),G[:len(G)//2],re.sub(r'(chat2-message2 chat: .* filled at the end )\d+',r'\g<1>90',G),G+'MEASURED CHAT PARTING x\n'):
        assert F!=G and judge(F,R)[0]=='FAIL',F[:300]; n+=1
    print(f'chatdefault_read.py: own test PASS, {n} planted faults seen')
if __name__=='__main__': test() if sys.argv[1:]==['test'] else sys.exit(main(sys.argv[1])!='PASS')
