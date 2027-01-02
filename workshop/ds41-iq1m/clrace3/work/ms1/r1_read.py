#!/usr/bin/env python3
"""r1_read.py LOG | place LOG | test : rules of R1, fixed on 26 Dec 2026 before any run (limits of the state checks in tools/iq_chat_run.hpp: KL at most 0.15 nats, best word at most 0.5 below the best of the reference;
 the numbers are checked here too, not only the printed PASS). KL, gap and filled slots added on 26 Dec after clctx's audit, still before any run.
 messages  six: chat 1 and 3 = 1,200 + 300 new words in tiles with normal math, chat 2 = 300 + 22 behind the stored state of 1,047,552 words, six words a step; no pause of the clock cut anything, the program ended
 matrices  120 matrices per card are p8, every answer ran with ship-row1 / ship-rows
 state     chat 2 behind its last message against the whole text from the kept state on PASS
 clean     chat 3 = chat 1 again: PASS behind the first message, and behind the second if the first answers are the same words
 slots     behind the short messages lent slots are in use of the engine; behind chat 2 at most a tenth of them; in chat 3 at least nine tenths again; no card without an expert in its slots
 memory    lowest value at least 64 MiB, no failed reading, at least 3 x (1 + 6) readings
 drafts    more than one word per step in every answer
 margin memory  only if the program announces it ("CHAT PARTING places: N", iq1m/chat-margin-memory): N margins, then card memory read on cards 0, 1, 2, then the lowest value. Older builds have neither line: not asked, no verdict.
Only told: speeds; how many more full slots would fit: (lowest - 64 MiB) / 4,546,560. That number is a proposal, not a proof: a chat with more slots needs its own run.
What R1 does not show: speed of a default, a text really read to 1M (the state is built), 8-bit prompt reading together with p8 (refused by the program).
 After run ms1_r1, 26 Dec: the line "message N of chat M (K new words): ... Nothing further is begun." is recognised too (stricter; such a run failed before as well, because rows of the table are missing). Nothing else in the rules changed.
 After run ms1_r1b, 26 Dec, before any run that prints the numbers (rule of the coordinator): an eighth point with three results.
 parting   the answers of chat 1 and chat 3 are the same words, or at the first other word the lower of the two words lies at most 0.15 below the best word when the equal words are read ONE AT A TIME (near tie).
           Above 0.15, not measured, or no such line: OPEN, exit 3, told with the widths of the steps; never a quiet pass. The same for the place of ms1_r1b if the run measured it (VJ_CHAT_PARTING).
           `place LOG` judges only that place, in the log of any chat run (0 near tie, 3 OPEN). Steps of several words, and whether the steps of a chat gave its words again, are told and do not turn the result."""
import re,sys
def near(kl,gap): return float(kl)<=0.15 and float(gap)<=0.5   # numbers of the log, not the PASS printed behind them
def judge(lines,h):
    l=[x for x in lines if x.startswith(h)]; v=re.match(re.escape(h)+r'(\d+) against (\d+) \| one word at a time: \1 lies (-?\d+\.\d+) above \2, best word \d+, the lower of the two (\d+\.\d+) below it \| ',l[0]) if len(l)==1 else None
    return bool(v) and v[1]!=v[2] and abs(float(v[3]))<=float(v[4])+2e-4 and float(v[4])<=0.15 and 'NEAR TIE' in l[0] and 'ABOVE THE LIMIT' not in l[0],h+(l[0][len(h):] if len(l)==1 else f'{len(l)} lines with a margin')
PLACE='given place, a1, word 159: '
def place(t): ok,x=judge(re.findall(r'^MEASURED CHAT PARTING (.*)$',t,re.M),PLACE); return ok and x[len(PLACE):].startswith('103764 against 11550 ') and 'prefill comparison PASS' in t,x
def read(t):
    r=[]; add=lambda n,ok,x='':r.append((n,bool(ok),str(x)[:420]))
    k=re.findall(r'TABLE chat (\d+) message (\d+) \| context (\d+) \| read (\d+) words, ([\d.]+) s, (\d+) words/s, (.*?) \| wrote (\d+) words, ([\d.]+) s, ([\d.]+) tok/s',t); how={x[0]+x[1]:x[6] for x in k}; no=re.findall(r'^CHAT (?:no time|message \d+ of chat \d+(?: \(\d+ new words\))?: (?!.*pauses)).*$|^.*CUT OFF.*$',t,re.M)
    add('messages',[x[0]+x[1] for x in k]==['11','12','21','22','31','32'] and all(how[a]=='normal math' for a in ('11','12','31','32')) and how['21']==how['22']=='six words a step' and all(int(x[2])>1047552 for x in k if x[0]=='2') and not no and 'prefill comparison PASS' in t and re.search(r'^peak memory C',t,re.M),str([x[:4]+x[6:7] for x in k])+' '.join(no))
    mat=re.findall(r'^SPEC MATRICES VJ_IQ_DENSE_P8=1: (\d+ \d+ \d+) matrices',t,re.M); m=re.findall(r'opt_m1=(0x[0-9a-f]+) opt_m6=(0x[0-9a-f]+)',t); add('matrices',mat and set(mat)=={'120 120 120'} and len(m)==6 and set(m)=={('0x7422000df597ffa','0x476228125f5b5ffa')},(mat,sorted(set(m))))
    s=re.findall(r'CHECK state of chat (\d+) after (\d+) messages, (\d+) words.*?from the kept state at (\d+) on: KL ([\d.-]+) nats, (.*?), gap ([\d.-]+): (PASS|FAIL)',t); add('state',len(s)==1 and s[0][:2]==('2','2') and s[0][3]=='1047552' and s[0][7]=='PASS' and near(s[0][4],s[0][6]),s)
    c=re.findall(r'CHECK chat 1 again as chat 3, message (\d): (bit for bit equal|not bit-equal), KL ([\d.-]+) nats, gap ([\d.-]+): (PASS|FAIL); answers (.*)',t); add('clean',c and c[0][0]=='1' and all(x[4]=='PASS' and near(x[2],x[3]) for x in c),c)
    l={a:int(b) for a,b in re.findall(r'^MEASURED SPEC-SLOTS (chat\d-message\d) .*lent (\d+)$',t,re.M)}; fill=re.findall(r'^MEASURED SPEC-SLOTS chat\d-message\d .*filled at the end (\d+) (\d+) (\d+),',t,re.M); g=lambda a:l.get(a,-1)
    add('slots',len(l)==len(fill)==6 and all(int(y)>0 for x in fill for y in x) and g('chat1-message1')>0 and max(g('chat2-message1'),g('chat2-message2'))*10<=g('chat1-message1') and g('chat3-message1')*10>=9*g('chat1-message1'),l)
    z=re.findall(r'^MEASURED SPEC-MEMORY lowest: (-?\d+) bytes left under 31.5 GiB, card (\d) at (\S+), (\d+) readings, (\d+) failed',t,re.M); add('memory',len(z)==1 and int(z[0][0])>=67108864 and int(z[0][3])>=21 and z[0][4]=='0',z)
    ev=re.findall(r'^(?:(CHAT) PARTING places: (\d+), card memory is read behind them$|MEASURED CHAT (PARTING) |MEASURED SPEC-MEMORY margin-check card (\d): used \d+ |MEASURED SPEC-MEMORY (lowest): )',t,re.M); ev=[''.join(x) for x in ev]; at=[x[4:] for x in ev if x.startswith('CHAT')]
    if at or any(x.isdigit() for x in ev): add('margin memory',len(at)==1 and int(at[0])>0 and ev==['CHAT'+at[0]]+['PARTING']*int(at[0])+['0','1','2','lowest'],ev) # only builds that announce the reading
    d=[float(x) for x in re.findall(r'MEASURED SPEC chat \S+ .*?tok/step=([\d.]+)',t)]; add('drafts',len(d)==6 and all(x>1 for x in d),d)
    part=[(m,int(n)) for m,n in re.findall(r'CHECK chat 1 again as chat 3, message (\d): .*answers part at word (\d+)$',t,re.M)]; lines=re.findall(r'^MEASURED CHAT PARTING (.*)$',t,re.M); need=[f'chat 1 against chat 3, message {m}, word {n}: ' for m,n in part]; tie=[]
    for h in need+[x.split(': ')[0]+': ' for x in lines if x.startswith('given place, ')]: tie.append(judge(lines,h))
    if c: r.append(('parting',True if all(x[0] for x in tie) else None,' || '.join(x[1] for x in tie)[:1800] or 'the same words'))
    told=[f'TOLD {x[0]}.{x[1]} context {x[2]:>7} read {x[3]:>5} words {x[4]:>6} s ({x[6]}), wrote {x[7]:>4} words {x[9]:>6} tok/s' for x in k]
    if len(z)==1: told.append(f'DERIVED {max(0,(int(z[0][0])-67108864)//4546560)} more full slots would fit beside the lowest value of this chat')
    return r,told
CARDS='/srv/dev/projects/ds41-iq1m/main/work/cards/'; SRC,NEW,MEM='1ac847c0','399a9184','6c19ce35' # commits, not worktrees: a worktree can move to another branch
def tool(commit,f): import subprocess; return subprocess.run(['git','-C','/srv/dev/projects/ds41-iq1m/clrace3/src','show',f'{commit}:tools/{f}'],capture_output=True,text=True,check=True).stdout
def test():
    # Text of the test: the real log ms1_r1 of 26 Dec. It lacks one line, SPEC MATRICES (--chat did not print it before 1ac847c0); that one is taken from the real log ms1_r2: --spec and --chat print it with the same function.
    t=open(CARDS+'ms1_r1.log',errors='replace').read(); q=dict((x[0],x[1]) for x in read(t)[0]); n=0
    mat=re.findall(r'^SPEC MATRICES.*$',open(CARDS+'ms1_r2.log',errors='replace').read(),re.M); assert len(mat)==1
    if 'SPEC MATRICES' not in t: assert [k for k in q if not q[k]]==['matrices'],q; a='MEASURED SPEC-MEMORY chat-loaded card 0'; assert t.count(a)==1; t=t.replace(a,mat[0]+'\n'+a); n+=1
    r,_=read(t); assert all(x[1] for x in r),r
    # Lines that no real log has shown yet are taken from the text of the program: the piece in front must stand there word for word.
    src=lambda f:tool(SRC,f); no=[('iq_chat_run.hpp','CHAT no time for message %zu of chat %zu','CHAT no time for message 2 of chat 3'),('iq_chat_run.hpp','CHAT no time for the state check of chat %zu','CHAT no time for the state check of chat 2'),
        ('iq_chat_run.hpp','CHAT message %zu of chat %zu (%zu new words): %s. Nothing further is begun.','CHAT message 2 of chat 3 (302 new words): no time for 302 words. Nothing further is begun.'),('iq_chat_run.hpp',', CUT OFF: the time is over','MEASURED CHAT 3 answer 2: 90 words in 1.000 s = 90.0 tok/s, 30 drafts, CUT OFF: the time is over; words 5')]
    for f,lit,line in no: assert lit in src(f),lit; assert not dict((x[0],x[1]) for x in read(t+line+'\n')[0])['messages'],line; n+=1
    pause='CHAT message %zu of chat %zu: %.1f s of pauses for the heat inside it, not counted'; assert pause in src('iq_chat_run.hpp') and all(x[1] for x in read(t+'CHAT message 2 of chat 3: 4.0 s of pauses for the heat inside it, not counted\n')[0]); n+=1
    S='from the kept state at 1047552 on: KL 0.00233 nats, same next word, gap 0.000: PASS'; A='message 1: bit for bit equal, KL 0.00000 nats, gap 0.000: PASS'; B='message 2: not bit-equal, KL 0.00028 nats, gap 0.000: PASS'; c3='SPEC-SLOTS chat3-message1 chat: usable 36 per card of 36 36 36 in card memory, filled at the end 237 442 237, lent 808'; c2='SPEC-SLOTS chat2-message2 chat: usable 36 per card of 36 36 36 in card memory, filled at the end 36 36 36, lent 0'
    for rule,a,b in (('matrices','120 120 120','120 119 120'),('matrices','VJ_IQ_DENSE_P8=1: 120','VJ_IQ_DENSE_P8=0: 120'),('matrices',mat[0]+'\n',''),('matrices','opt_m6=0x476228125f5b5ffa','opt_m6=0x20005f5b5ffa'),('state',S,S.replace('0.00233','0.40000')),('state',S,S.replace('0.00233','0.15001')),('state',S,S.replace('gap 0.000','gap 0.900')),('state',S,S.replace('PASS','FAIL')),('state',S,S.replace('1047552','262144')),
        ('clean',A,A.replace('KL 0.00000','KL 0.16000')),('clean',A,A.replace('gap 0.000','gap 0.501')),('clean',A,A.replace('PASS','FAIL')),('clean',B,B.replace('KL 0.00028','KL 0.15100')),('clean',B,B.replace('PASS','FAIL')),('slots',c3,c3.replace('lent 808','lent 0')),('slots',c2,c2.replace('lent 0','lent 808')),('slots',c2,c2.replace('end 36 36 36','end 0 36 36')),('slots','MEASURED SPEC-SLOTS chat1','x'),
        ('messages','| context 1047852','| context 47852'),('messages','normal math | wrote','8-bit bundle | wrote'),('messages','six words a step | wrote','normal math | wrote'),('messages','prefill comparison PASS','prefill comparison FAIL'),('messages','\npeak memory C','\nx'),('memory','lowest: 373587968','lowest: 67108863'),('memory',' 21 readings',' 20 readings'),('memory',' 0 failed',' 3 failed'),('drafts','tok/step=2.369','tok/step=1.000')):
        assert a in t,(rule,a); q=dict((x[0],x[1]) for x in read(t.replace(a,b,1))[0]); assert not q[rule],(rule,a,b); n+=1
    # The eighth point. Real log with a parting: ms1_r1b (no margin in it: OPEN). The line with the margin is what the real function printed on the stand-ins (parting_lines.txt, test_chat_run of iq1m/chat-parting), with chat numbers, message, word and words of this log.
    b=open(CARDS+'ms1_r1b.log',errors='replace').read(); g=lambda x:dict((y[0],y[1]) for y in read(x)[0]); q=g(b); assert q.pop('parting') is None and all(q.values()),q; assert g(t)['parting'] is True; n+=2
    own,place=[x.rstrip('\n') for x in open(__file__.rsplit('/',1)[0]+'/parting_lines.txt')]; own=re.sub(r'chat 1 against chat 2, message 1, word \d+','chat 1 against chat 3, message 1, word 159',own).replace('steps of chat 2','steps of chat 3').replace('888','103764').replace('777','11550'); place=place.replace('m0','a1').replace('777','103764').replace('888','11550')
    low='the lower of the two 0.1000 below it'; assert low in own and low in place and 'NEAR TIE' in own
    for x,want in ((own,True),(own+'\n'+place,True),(place,None),(own.replace(low,low.replace('0.1000','0.1500')),True),(own.replace(low,low.replace('0.1000','0.1501')),None),(own+'\n'+place.replace(low,low.replace('0.1000','0.1600')),None),(own.replace('word 159','word 158'),None),(own.replace('message 1,','message 2,'),None),(own+'\n'+own,None),
        (own.split(' | ')[0]+' | NOT MEASURED: no time',None),(own+'\n'+place.split(' | ')[0]+' | NOT MEASURED: no time',None),(own.replace(low,low.replace('0.1000','0.0500')),None)):
        q=g(b+x+'\n'); assert q.pop('parting') is want and all(q.values()),(x[:300],want); n+=1
    for z in (own,place): # 0.15004 is printed as 0.1500: the word of the program counts too
        w=z.replace(low,low.replace('0.1000','0.1500')).replace('NEAR TIE','ABOVE THE LIMIT'); assert w!=z and judge([w.split('MEASURED CHAT PARTING ',1)[1]],w.split('MEASURED CHAT PARTING ',1)[1].split(': ')[0]+': ')[0] is False,w; n+=1
    for x,want in ((given:=globals()['place'])(b+place+'\n'),True),(given(b+place.replace(low,low.replace('0.1000','0.1501'))+'\n'),False),(given(b),False),(given(place),False): assert x[0] is want,x; n+=1
    for f in ('NOT MEASURED: %s','lies %.4f above %d, best word %d, the lower of the two %.4f below it%s'): assert f in tool(NEW,'iq_chat_parting.hpp'),f; n+=1
    # Card memory behind the margins: real log ms1_r1c (two margins), the new lines put where the program prints them.
    c=open(CARDS+'ms1_r1c.log',errors='replace').read(); assert 'margin memory' not in g(c) and all(g(c).values()); say='CHAT PARTING places: 2, card memory is read behind them\n'; M=re.findall(r'^MEASURED CHAT PARTING .*\n',c,re.M); assert len(M)==2
    mem=[x.replace('chat3-message2','margin-check') for x in re.findall(r'^MEASURED SPEC-MEMORY chat3-message2 .*\n',c,re.M)]; assert len(mem)==3; new=c.replace(M[0],say+M[0]).replace(M[1],M[1]+''.join(mem)).replace(' 21 readings',' 24 readings'); assert g(new)['margin memory'] is True and all(g(new).values()); n+=2
    for x in (new.replace(''.join(mem),''),new.replace(mem[1],''),new.replace(say,''),new.replace('places: 2','places: 3'),new.replace(M[1],''),new.replace(mem[2],mem[1]),new.replace(''.join(mem),'').replace(M[0],''.join(mem)+M[0]),new.replace(''.join(mem),'')+''.join(mem),new.replace(mem[0],'SPEC-MEMORY margin-check card 0: not readable\n')): assert x!=new and g(x)['margin memory'] is False,x[-600:]; n+=1
    q=tool(MEM,'iq_chat_run.hpp'); assert 'CHAT PARTING places: %zu, card memory is read behind them\\n' in q and 'card_memory(dev,"margin-check")' in q; n+=1
    assert not any(x[1] for x in read('')[0]); print(f'PASS r1_read: {n} cases, text = real log')
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['test']: test(); sys.exit()
    if len(a)==2 and a[0]=='place': ok,x=place(open(a[1],errors='replace').read()); print('RESULT','NEAR TIE' if ok else 'OPEN',x); sys.exit(0 if ok else 3)
    if len(a)!=1: sys.exit(__doc__)
    r,told=read(open(a[0],errors='replace').read())
    for n,ok,x in r: print('PASS' if ok else 'OPEN' if ok is None else 'FAIL',n,x)
    print('\n'.join(told)); bad=any(x[1] is False for x in r); wait=any(x[1] is None for x in r)
    print('RESULT','FAIL' if bad else 'OPEN: the seven rules pass, but the answers part and it is not shown that the two words are nearly level' if wait else 'PASS: chats with p8 matrices work, also behind a real tail on a built state'); sys.exit(1 if bad else 3 if wait else 0)
