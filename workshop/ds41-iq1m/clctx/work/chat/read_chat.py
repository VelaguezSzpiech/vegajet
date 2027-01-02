# read_chat.py LOG : reads a run of chat.sh. RULES, written before the run (limits in tools/iq_chat_run.hpp):
#  function  handover rule 1 and rule 2 PASS (rule 2 from chat5 on: first word only; the 5 % limit for the distance of the rows was refuted by chat3); the state of both tile chats PASS; six messages of the tile chats and the one read six words a step are all there; program PASS.
#  switches  the masks printed for every answer are ship-row1 / ship-rows, and their expert kernels ran at more than one row.
#  use       chat 1 and 2, messages up to 4,096 words read with the 8-bit bundle, the two behind them with normal math; every answer was drafted (tokens per step over 1).
#  speed     only reported, there is no arm of today beside it: words per second read (with the Engram rows from disk) and written. No credit for a merge.
import re,sys
t=open(sys.argv[1],errors='replace').read(); ok=True
def rule(n,good,x=''):
    global ok; ok&=bool(good); print(('PASS ' if good else 'FAIL ')+n,x)
r=re.search(r'rule 1 handover (\w+), rule 2 (?:rounding|first word) (\w+) \(([^)]*)\)([^\n]*)',t); rule('start of the draft model',r and r[1]==r[2]=='PASS',r and r[3]+r[4])
s=re.findall(r'CHECK state of chat (\d+) .*?KL ([\d.-]+) nats, (.*?): (PASS|FAIL)',t); rule('state after the last message',len(s)==2 and all(x[3]=='PASS' for x in s),s)
rows=re.findall(r'TABLE chat (\d+) message (\d+) \| context (\d+) \| read (\d+) words, ([\d.]+) s, (\d+) words/s, (.*?) \| wrote (\d+) words, ([\d.]+) s, ([\d.]+) tok/s',t)
rule('all messages',[(x[0],x[1]) for x in rows]==[('1','1'),('1','2'),('1','3'),('2','1'),('2','2'),('2','3'),('3','1')],len(rows))
rule('kind of reading',rows and all(x[6]==('six words a step' if x[0]=='3' else '8-bit bundle' if int(x[2])<=4096 else 'normal math') for x in rows))
m=re.findall(r'opt_m1=(0x[0-9a-f]+) opt_m6=(0x[0-9a-f]+)',t); rule('switches really set: ship-row1 and ship-rows in every answer',len(m)>=len(rows)>0 and set(m)=={('0x7422000df597ffa','0x476228125f5b5ffa')},sorted(set(m)))
g={k:sorted(set(re.findall(k+r' ran .*?rows=(\d)',t))) for k in ('GU_DEAL','DOWN_TOKS')}; rule('expert kernels ran at several rows, never at one',all(v and '1' not in v for v in g.values()),g)
d=[float(x) for x in re.findall(r'MEASURED SPEC chat \S+ .*?tok/step=([\d.]+)',t)]; rule('drafts accepted in every answer',len(d)==len(rows) and all(x>1 for x in d),d)
rule('program ended well','prefill comparison PASS' in t)
print('\nMEASURED  chat.message  context  read words  s  words/s  how | written  s  tok/s')
for x in rows: print(f'          {x[0]}.{x[1]:<11}{x[2]:>8}{x[3]:>12}{x[4]:>6}{x[5]:>7}  {x[6]:<17}|{x[7]:>8}{x[8]:>7}{x[9]:>7}')
for l in re.findall(r'MEASURED CHAT CHECK rows.*|MEASURED CHAT CHECK handover.*|MEASURED CHAT \d whole.*|.*peak memory.*',t): print(l[:300])
print('RESULT','PASS' if ok else 'FAIL'); sys.exit(not ok)
