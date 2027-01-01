"""chatfast_read.py LOG | test : card check of the default of --chat with the 8-bit reading kept (proof chat-slots92-1m). Fixed on 26 Dec before the run. One load, nothing named, chats of cs1_s36, VJ_CHAT_CHECK=state.
 functions  every rule of clrace3/work/ms1/r1_read.py except its two on normal math and p8 (short chat again as before, lent slots back, at least 64 MiB of card memory free, state behind 1M); a margin that is only OPEN is told
 default    the line SPEC STACK says 92 slots (36 + 56) "default" and normal matrices "not set"; all six answers with 92 usable slots per card, behind chat 2 at least nine tenths of them filled; no p8 matrices, today's decode switches
 reading    the four messages of chat 1 and 3 with the 8-bit bundle, their 1,200 words at 490 words/s or more (547 to 603 MEASURED in chat2, chat4win, chatlong with 36 slots, older builds)
 state      the state of each of the three chats against the whole text with normal math: KL at most 0.15 nats, gap at most 0.5
 wait       behind 1M, at the same mix of rows, the wait for RAM experts per step at least 1,000 us lower than in cs1_s36 and cs4_s36 (36 slots; other loads, p8), mean of both, and lower than each
 cpus       SPEC CPUS: the host threads may run on A, not on B, none "not possible"
 Told: speeds, lowest free memory, median step against cs1/cs4 (p8 there, so no verdict), words of chat 1 against chat2.log (36 slots, 8-bit bundle, older build; drafts are cut by the clock, so other words are no verdict)."""
import re,sys,importlib.util
sys.dont_write_bytecode=True
P='/srv/dev/projects/ds41-iq1m/'; rd=lambda f: open(P+f,errors='replace').read()
def r1(): s=importlib.util.spec_from_file_location('r1',P+'clrace3/work/ms1/r1_read.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
G={}; exec(rd('clctx/work/chatslots/chatslots_read.py').split("if sys.argv[1:]==['test']")[0],G); far,pair=G['far'],G['pair']
STACK=r'^SPEC STACK slots per card 92: 36 of 4546560 bytes and 56 of 2498560 bytes \(card 1: full ones\) \(default, two sizes default\); dense matrices normal \(not set\);'
TABLE=r'TABLE chat (\d+) message (\d+) \| context (\d+) \| read (\d+) words, [\d.]+ s, (\d+) words/s, (.*?) \| wrote (\d+) words, [\d.]+ s, ([\d.]+) tok/s'
def judge(t,R,old):
    k=re.findall(TABLE,t); short=[x for x in k if x[0] in '13']; z=t.replace('8-bit bundle | wrote','normal math | wrote')
    v=[x for x in R.read(z)[0] if x[0]!='matrices']; o=[(x[0],{True:'PASS',False:'FAIL'}.get(x[1],'OPEN'),'' if x[1] is True else str(x[2])[:200]) for x in v]; add=lambda n,ok,x: o.append((n,'PASS' if ok else 'FAIL',str(x)[:330]))
    u=re.findall(r'^MEASURED SPEC-SLOTS chat(\d)-message(\d) chat: usable (\d+) per card of (\d+ \d+ \d+) in card memory, filled at the end (\d+) (\d+) (\d+)',t,re.M); f=[x for x in u if x[0]=='2']; m=re.findall(r'opt_m1=(0x[0-9a-f]+) opt_m6=(0x[0-9a-f]+)',t)
    add('default',len(re.findall(STACK,t,re.M))==1 and len(u)==6 and all(x[2]=='92' and x[3]=='92 92 92' for x in u) and len(f)==2 and all(int(y)>=83 for y in f[1][4:]) and 'SPEC MATRICES VJ_IQ_DENSE_P8=1' not in t and len(m)==6 and set(m)=={('0x7422000df597ffa','0x476228125f5b5ffa')},[x[2:] for x in u])
    first=[x for x in short if x[3]=='1200']; add('reading',len(short)==4 and all(x[5]=='8-bit bundle' for x in short) and len(first)==2 and all(int(x[4])>=490 for x in first),[x[3:6] for x in short])
    s=re.findall(r'CHECK state of chat (\d+) after 2 messages, .*?: KL ([\d.-]+) nats, .*?, gap ([\d.-]+): (PASS|FAIL)',t); add('states',[x[0] for x in s]==['1','2','3'] and all(x[3]=='PASS' and float(x[1])<=.15 and float(x[2])<=.5 for x in s),s)
    n=far(t); w=[pair(far(x),n) for x in old]; ok=None not in w and bool(n); add('wait',ok and (w[0][1]+w[1][1])/2>=1000 and min(w[0][1],w[1][1])>0,'%.0f and %.0f us less a step, RAM experts %.1f and %.1f fewer, median step %.2f and %.2f ms less (p8 there)'%(w[0][1],w[1][1],w[0][0],w[1][0],w[0][2],w[1][2]) if ok else 'no steps to compare')
    c=re.findall(r'^SPEC CPUS .*$',t,re.M); q=re.search(r'may run on ([\d,-]+) \(\d+ of \d+\), not on ([\d,-]+): .*, 0 not possible',c[0]) if c else None; add('cpus',q and all('may run on' in x and ' 0 not possible' in x for x in c),c)
    if 'CHAT PARTING places' not in t and 'MEASURED CHAT PARTING' in t: add('margin memory',False,'a margin was measured, but no reading of the card memory was announced')
    return ('FAIL' if any(x[1]=='FAIL' for x in o) else 'PASS'),o
def words(t): return {m[0]:m[1].split() for m in re.findall(r'^MEASURED CHAT 1 answer (\d+): .*?; words ([\d ]+)',t,re.M)}
def old(): return [rd('clctx/work/cards/cs1_s36.log'),rd('clctx/work/cards/cs4_s36.log')]
def main(f):
    t=open(f,errors='replace').read(); v,o=judge(t,r1(),old()); [print(b,a,'' if b=='PASS' and a not in('default','reading','states','wait','cpus') else c) for a,b,c in o]
    for m in re.findall(TABLE,t): print(f'TOLD chat {m[0]} message {m[1]} context {m[2]}: read {m[3]} words, {m[4]} words/s ({m[5]}); wrote {m[6]}, {m[7]} tok/s')
    a,b=words(t),words(rd('main/work/cards/chat2.log'))
    for k in ('1','2'):
        if k in a and k in b: x,y=a[k],b[k]; n=next((i for i,(p,q) in enumerate(zip(x,y)) if p!=q),None); print(f'TOLD answer {k} of chat 1 against chat2.log:','the same words' if n is None and len(x)==len(y) else f'parts at word {n} of {len(x)} and {len(y)}')
    print('TOLD lowest free',*re.findall(r'SPEC-MEMORY lowest: (-?\d+)',t)); print('RESULT',v); return v
def test():
    R=r1(); O=old(); A=rd('clctx/work/cards/cs2_auto.log'); assert judge(A,R,O)[0]=='FAIL'
    G=A.replace('slots per card 140: 48 of 4546560 bytes and 92 of 2498560 bytes (card 1: full ones) (named, two sizes named); dense matrices p8 (named)','slots per card 92: 36 of 4546560 bytes and 56 of 2498560 bytes (card 1: full ones) (default, two sizes default); dense matrices normal (not set)').replace('usable 140 per card of 140 140 140','usable 92 per card of 92 92 92').replace('filled at the end 140 140 140','filled at the end 92 92 92')
    G=re.sub(r'^SPEC MATRICES.*\n','',G,flags=re.M); G=re.sub(r'(\d+) words/s, normal math \| wrote','560 words/s, 8-bit bundle | wrote',G); L=re.search(r'^MEASURED CHAT CHECK state of chat 1 .*\n',rd('main/work/cards/chat2.log'),re.M)[0].replace('after 3 messages, 1933','after 2 messages, 1900')
    i=G.index('MEASURED CHAT CHECK state of chat 2'); j=G.index('\n',i)+1; G=G[:i]+L+G[i:j]+L.replace('chat 1','chat 3')+G[j:]
    G='SPEC CPUS host threads: may run on 0-2,4-8,12-14,16-20 (16 of 18), not on 3,15: interrupt 138 of display card <pci-09> goes to processor 15; 9 threads set, 0 with a set of their own left alone, 0 not possible\n'+G
    v,o=judge(G,R,O); assert v=='PASS',o; n=0; slow=re.sub(r'(\d):(\d+)/([\d.]+)/(\d+)',lambda x:f'{x[1]}:{x[2]}/{x[3]}/{int(x[4])+1200}',G)
    for F in (G[G.index('\n')+1:],G.replace('0 not possible','2 not possible'),G.replace('normal (not set)','p8 (default)'),G.replace('usable 92','usable 82'),re.sub(r'lowest: \d+','lowest: 60000000',G),re.sub(r'(CHECK state of chat 2 .*): PASS',r'\1: FAIL',G),re.sub(r'(CHECK state of chat 3 .*KL )[\d.]+',r'\g<1>0.20000',G),
              G.replace(L,''),G[:len(G)//2],re.sub(r'(chat2-message2 chat: .* filled at the end )\d+',r'\g<1>60',G),G+'MEASURED CHAT PARTING x\n',G.replace('560 words/s, 8-bit bundle','480 words/s, 8-bit bundle'),G.replace('8-bit bundle | wrote','normal math | wrote',1),'SPEC MATRICES VJ_IQ_DENSE_P8=1: 120 120 120 matrices\n'+G,slow,G.replace('opt_m6=0x476228125f5b5ffa','opt_m6=0x20005f5b5ffa',1)):
        assert F!=G and judge(F,R,O)[0]=='FAIL',F[:300]; n+=1
    print(f'chatfast_read.py: own test PASS, {n} planted faults seen')
if __name__=='__main__': test() if sys.argv[1:]==['test'] else sys.exit(main(sys.argv[1])!='PASS')
