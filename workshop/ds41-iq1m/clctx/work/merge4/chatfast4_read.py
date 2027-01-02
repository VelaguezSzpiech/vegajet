"""chatfast4_read.py LOG | test : the run of chatfast_read.py with a fourth chat "b1,b2" behind the three (order of the coordinator, 26 Dec, fixed before the run).
 chats 1 to 3  exactly the rules of chatfast_read.py, file unchanged: the lines of chat 4 (one block behind chat 3, and its rows of the table) are taken out, nothing else. Lines for the whole run (lowest memory, verdict of the program) stay in.
 chat 4        by itself:
  reading      message 1 = 2,900 new words with the 8-bit bundle; message 2 = 1,300 and 1 to 3 more, context past 4,096 words, normal math in 2 tiles
  memory       6 readings of the cards behind its messages, and all readings behind any message of the run, at least 64 MiB left each; lowest of the run too, at least 27 readings, none failed
  slots        92 usable per card behind both messages
  drafts       both answers with more than one word per step and today's decode switches
  state        against its whole text with normal math: KL at most 0.15 nats, gap at most 0.5
  cpus         every SPEC CPUS line of the whole run, those inside chat 4 too: none "not possible"
 PASS (exit 0) only if both parts pass. FAIL (1). NOT TESTED (3): the time guard of the program left something of chat 4 out and nothing else is wrong. Then the program itself ends without its PASS; whether chats 1 to 3 pass apart
 from that verdict is told, but the result is no pass.
 Told: speeds, and words of chat 4 against chat 2 of chat2.log (36 slots, same texts, older build; drafts are cut by the clock, so other words are no verdict)."""
import re,sys,importlib.util
sys.dont_write_bytecode=True
W='/srv/dev/projects/ds41-iq1m/clctx/work/merge4/'; MIB64=67108864
def mod(): s=importlib.util.spec_from_file_location('cf',W+'chatfast_read.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
MINE=r'(?i)\bchat ?4\b|\bchat4-'
END=r'^(MEASURED CHAT TABLE|CHAT PARTING places|MEASURED CHAT PARTING|MEASURED SPEC-MEMORY (margin-check|lowest)|MEASURED phase|MEASURED stats|prefill comparison)'
def split(t):
    """(text without chat 4, block of chat 4, its rows of the table)"""
    L=t.splitlines(True); w=[i for i,l in enumerate(L) if l.startswith('MEASURED CHAT 3 whole')]
    if len(w)!=1: return t,'',''
    a=next((i for i in range(w[0]+1,len(L)) if re.search(MINE,L[i]) and not re.match(END,L[i])),None)
    b=len(L) if a is None else next((i for i in range(a,len(L)) if re.match(END,L[i])),len(L)); a=b if a is None else a
    rest=L[:a]+L[b:]; row=[l for l in rest if l.startswith('MEASURED CHAT TABLE chat 4 ')]
    return ''.join(l for l in rest if not l.startswith('MEASURED CHAT TABLE chat 4 ')),''.join(L[a:b]),''.join(row)
LATE=r'^CHAT no time for .* of chat 4$|^CHAT state check of chat 4: .*(?:no time|the time is over).*$|^CHAT message \d+ of chat 4 .*(?:no time|the time is over).*$|^MEASURED CHAT 4 answer .*CUT OFF: the time is over.*$'
def four(t,b,row,cf):
    o=[]; add=lambda n,ok,x: o.append((n,'PASS' if ok else 'FAIL',str(x)[:330]))
    m=re.findall(r'^MEASURED CHAT 4 message (\d) \((\w+)\): context (\d+) to (\d+), (\d+) new words read in [\d.]+ s = [\d.]+ words/s \((.*?), (\d+) tiles;',b,re.M); k=re.findall(cf.TABLE,row)
    add('reading',len(m)==2 and [x[:2] for x in m]==[('1','b1'),('2','b2')] and m[0][2]=='0' and m[0][4:6]==('2900','8-bit bundle') and 1300<=int(m[1][4])<=1303 and 2900<int(m[1][2])<=4096<int(m[1][3]) and m[1][5:]==('normal math','2') and [x[5] for x in k]==['8-bit bundle','normal math'],m)
    r=re.findall(r'^MEASURED SPEC-MEMORY (chat\d-message\d) card (\d): .*?left under 31.5 GiB (-?\d+)',t,re.M); mine=[x for x in r if x[0].startswith('chat4-')]; z=re.findall(r'^MEASURED SPEC-MEMORY lowest: (-?\d+) bytes left under 31.5 GiB, card \d at (\S+), (\d+) readings, (\d+) failed',t,re.M)
    add('memory',sorted(x[:2] for x in mine)==[(f'chat4-message{a}',str(c)) for a in (1,2) for c in range(3)] and len(r)==24 and all(int(x[2])>=MIB64 for x in r) and len(z)==1 and int(z[0][0])>=MIB64 and int(z[0][2])>=27 and z[0][3]=='0',(z,'chat 4: '+' '.join(x[2] for x in mine)))
    u=re.findall(r'^MEASURED SPEC-SLOTS chat4-message\d chat: usable (\d+) per card of (\d+ \d+ \d+) in card memory',b,re.M); add('slots',u==[('92','92 92 92')]*2,u)
    d=[float(x) for x in re.findall(r'^MEASURED SPEC chat \S+ .*?tok/step=([\d.]+)',b,re.M)]; q=re.findall(r'opt_m1=(0x[0-9a-f]+) opt_m6=(0x[0-9a-f]+)',b); add('drafts',len(d)==2 and all(x>1 for x in d) and q==[('0x7422000df597ffa','0x476228125f5b5ffa')]*2,(d,q))
    s=re.findall(r'^MEASURED CHAT CHECK state of chat 4 after 2 messages, (\d+) words, against the whole text read at once with normal math: KL ([\d.-]+) nats, .*?, gap ([\d.-]+): (PASS|FAIL)',b,re.M); add('state',len(s)==1 and int(s[0][0])>4096 and float(s[0][1])<=.15 and float(s[0][2])<=.5 and s[0][3]=='PASS',s)
    c=re.findall(r'^SPEC CPUS .*$',t,re.M); add('cpus',c and all(' 0 not possible' in x for x in c),len(c)); return o
def judge(t,cf,R,old):
    rest,b,row=split(t); v,first=cf.judge(rest,R,old); mine=four(t,b,row,cf); late=re.findall(LATE,b,re.M); note=[]
    if late:
        asif=re.sub(r'^prefill comparison (?!PASS).*$','prefill comparison PASS ',rest,flags=re.M); w=cf.judge(asif,R,old)[0]; hard=four_hard(mine,t)
        note=['chat 4 found no time: '+' | '.join(late)[:300],'chats 1 to 3 apart from the verdict of the program: '+w]+hard
        return ('NOT TESTED' if w=='PASS' and not hard else 'FAIL'),first,mine,note
    return ('PASS' if v=='PASS' and all(x[1]=='PASS' for x in mine) else 'FAIL'),first,mine,note
def four_hard(mine,t):
    """what is wrong even though chat 4 ended early: a reading under the limit, a failed state check, a processor"""
    bad=[f'card memory {x}' for x in re.findall(r'^MEASURED SPEC-MEMORY chat\d-message\d card \d: .*?left under 31.5 GiB (-?\d+)',t,re.M) if int(x)<MIB64]
    s=re.search(r'^MEASURED CHAT CHECK state of chat 4 .*: FAIL',t,re.M); return bad+(['state check of chat 4 failed'] if s else [])+[f'rule {a}' for a,b,_ in mine if a=='cpus' and b=='FAIL']
def words(t,c): return {m[0]:m[1].split() for m in re.findall(rf'^MEASURED CHAT {c} answer (\d+): .*?; words ([\d ]+)',t,re.M)}
def main(f):
    t=open(f,errors='replace').read(); cf=mod(); v,first,mine,note=judge(t,cf,cf.r1(),cf.old()); [print(b,'chats 1-3',a,'' if b=='PASS' and a not in ('default','reading','states','wait','cpus') else c) for a,b,c in first]; [print(b,'chat 4',a,c) for a,b,c in mine]; [print('NOTE',x) for x in note]
    for m in re.findall(cf.TABLE,t): print(f'TOLD chat {m[0]} message {m[1]} context {m[2]}: read {m[3]} words, {m[4]} words/s ({m[5]}); wrote {m[6]}, {m[7]} tok/s')
    for a,b,n in ((cf.words(t),words(cf.rd('main/work/cards/chat2.log'),1),'1'),(words(t,4),words(cf.rd('main/work/cards/chat2.log'),2),'4')):
        for k in ('1','2'):
            if k in a and k in b: x,y=a[k],b[k]; i=next((i for i,(p,q) in enumerate(zip(x,y)) if p!=q),None); print(f'TOLD answer {k} of chat {n} against chat2.log:','the same words' if i is None and len(x)==len(y) else f'parts at word {i} of {len(x)} and {len(y)}')
    print('RESULT',v); return v
def test():
    cf=mod(); R,O=cf.r1(),cf.old(); real,got=cf.judge,[]
    def spy(t,*a): r=real(t,*a); got.append(t) if r[0]=='PASS' else None; return r
    cf.judge=spy; cf.test(); cf.judge=real; G=got[0]                                  # the good text of its own test, three chats
    c2=cf.rd('main/work/cards/chat2.log').splitlines(True); i=next(k for k,l in enumerate(c2) if l.startswith('MEASURED CHAT 2 message 1')); j=next(k for k,l in enumerate(c2) if l.startswith('MEASURED CHAT 2 message 3')); mem=[l for l in G.splitlines(True) if 'chat3-message' in l]
    a=next(k for k in range(i,j) if c2[k].startswith('MEASURED CHAT 2 message 2')); st=next(l for l in c2 if l.startswith('MEASURED CHAT CHECK state of chat 2')).replace('after 3 messages, 4624','after 2 messages, 4401')
    keep=lambda x: [l for l in x if not l.startswith('SPEC CPUS')]; put=lambda n: [l.replace('chat3-','chat4-') for l in mem if f'message{n}' in l]
    B=''.join(keep(c2[i:a])+put(1)+keep(c2[a:j])+put(2)+['MEASURED CHAT 4 whole: 4202 words read in 9.29 s, 398 written in 4.12 s = 96.6 tok/s\n',st]).replace('CHAT 2 ','CHAT 4 ').replace('of chat 2 ','of chat 4 '); T=''.join(l for l in c2 if re.match(r'MEASURED CHAT TABLE chat 2 message [12] ',l)).replace('chat 2','chat 4')
    x=G.index('MEASURED CHAT TABLE chat 1 message 1'); y=G.index('MEASURED SPEC-MEMORY lowest'); F=(G[:x]+B+G[x:y]+T+G[y:]).replace(' 21 readings',' 27 readings')
    assert split(F)[0]==G.replace(' 21 readings',' 27 readings'); r=judge(F,cf,R,O); assert r[0]=='PASS',r; assert judge(G,cf,R,O)[0]=='FAIL'; n=1
    sub=lambda p,q,t=F: re.sub(p,q,t,count=1,flags=re.M); left=r'(^MEASURED SPEC-MEMORY %s card %d: .*left under 31.5 GiB )\d+'
    m2='MEASURED CHAT 4 message 2 (b2): '
    faults={'b1 with normal math':sub(r'(^MEASURED CHAT 4 message 1 .*)8-bit bundle',r'\1normal math'),'b2 with the bundle':sub(r'(^MEASURED CHAT 4 message 2 .*)normal math',r'\g<1>8-bit bundle'),'b2 in one tile':sub(r'(^MEASURED CHAT 4 message 2 .*)2 tiles',r'\g<1>1 tiles'),'b2 ends at 4,096':sub(r'to 4401','to 4096'),
      'b2 missing':F.replace(m2,'x'),'table row missing':F.replace('MEASURED CHAT TABLE chat 4 message 2','x'),'card 2 under 64 MiB behind b1':sub(left%('chat4-message1',2),r'\g<1>67108863'),'card 0 under 64 MiB behind b2':sub(left%('chat4-message2',0),r'\g<1>60000000'),'under 64 MiB behind a message of chat 3':sub(left%('chat3-message1',1),r'\g<1>60000000'),
      'lowest under 64 MiB':sub(r'lowest: \d+','lowest: 60000000'),'only 24 readings':F.replace(' 27 readings',' 24 readings'),'a failed reading':F.replace(' 0 failed',' 1 failed'),'36 slots in chat 4':sub(r'(^MEASURED SPEC-SLOTS chat4-message2 chat: )usable 92',r'\1usable 36'),'one word a step':sub(r'(^MEASURED SPEC chat b2 .*tok/step=)[\d.]+',r'\g<1>1.000'),
      'other switches':F[:F.index(m2)]+F[F.index(m2):].replace('opt_m6=0x476228125f5b5ffa','opt_m6=0x20005f5b5ffa',1),'state FAIL':sub(r'(^MEASURED CHAT CHECK state of chat 4 .*): PASS',r'\1: FAIL'),'state KL 0.2, PASS printed':sub(r'(^MEASURED CHAT CHECK state of chat 4 .*KL )[\d.]+',r'\g<1>0.20000'),'no state check, nothing said':sub(r'^MEASURED CHAT CHECK state of chat 4 .*\n',''),
      'a processor inside chat 4':F.replace(m2,'SPEC CPUS host threads: may run on 0-2 (3 of 18), not on 3: x; 9 threads set, 2 not possible\n'+m2),'program FAIL':F.replace('prefill comparison PASS','prefill comparison FAIL x'),'chat 1 fault':sub(r'(^MEASURED CHAT TABLE chat 1 message 1 .*)8-bit bundle',r'\1normal math'),'chat 2 state FAIL':sub(r'(CHECK state of chat 2 .*): PASS',r'\1: FAIL'),'cut log':F[:F.index(m2)]}
    for k,t in faults.items(): assert t!=F,k; r=judge(t,cf,R,O)[0]; assert r=='FAIL',(k,r); n+=1
    fail=lambda t: t.replace('prefill comparison PASS','prefill comparison FAIL'); s4=re.search(r'^MEASURED CHAT CHECK state of chat 4 .*\n',F,re.M)[0]; cut=F.index(m2); endb=F.index('MEASURED CHAT TABLE chat 1 message 1'); late={'no time for b2':fail(F[:cut]+'CHAT no time for message 2 of chat 4\n'+F[endb:]).replace('27 readings','24 readings'),'no time for the state check':fail(F.replace(s4,'CHAT no time for the state check of chat 4\n')),
      'b2 does not fit':fail(F[:cut]+'CHAT message 2 of chat 4 (1302 new words): no time for 1302 words in tiles. Nothing further is begun.\n'+F[endb:]).replace('27 readings','24 readings'),'chat 4 not begun':fail(F[:F.index('MEASURED CHAT 4 message 1')]+'CHAT no time for message 1 of chat 4\n'+F[endb:]).replace(T,'').replace('27 readings','21 readings')}
    for k,t in late.items(): r=judge(t,cf,R,O); assert r[0]=='NOT TESTED',(k,r); n+=1
    for k,t in {'no time, and chat 1 is wrong':re.sub(r'(TABLE chat 1 message 1 .*)8-bit bundle',r'\1normal math',late['no time for b2']),'no time, and memory too low behind b1':re.sub(left%('chat4-message1',0),r'\g<1>60000000',late['no time for b2'],flags=re.M),'no time, and lowest too low':re.sub(r'lowest: \d+','lowest: 60000000',late['no time for b2']),'no time for chat 3':late['no time for b2'].replace('message 2 of chat 4','message 2 of chat 3')}.items(): r=judge(t,cf,R,O)[0]; assert r=='FAIL',(k,r); n+=1
    print(f'chatfast4_read.py: own test PASS, {n} cases: good text, {len(faults)} planted faults, {len(late)} times out of time = NOT TESTED, 4 times out of time with a fault = FAIL')
if __name__=='__main__': test() if sys.argv[1:]==['test'] else sys.exit({'PASS':0,'FAIL':1}.get(main(sys.argv[1]),3))
