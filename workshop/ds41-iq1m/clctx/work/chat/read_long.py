# read_long.py LOG : reads a run of long.sh. RULES, written before the run (limits in tools/iq_chat_run.hpp, unchanged since chat2: KL at most 0.15 nats, best word at most 0.5 below the best of the reference):
#  long    chat 2 goes on from 12,288 kept words, message 1 in tiles with normal math, 2 and 3 six words a step behind 16,384; its state at the end against the whole text read at once PASS.
#  clean   chat 3 = chat 1 again: the state behind its messages PASS (behind the second only if the first answers are the same words). Bit equality and the answers are only reported.
#  all     seven messages, one state check, every answer drafted, program PASS. Speeds only reported.
import re,sys
t=open(sys.argv[1],errors='replace').read(); ok=True
def rule(n,good,x=''):
    global ok; ok&=bool(good); print(('PASS ' if good else 'FAIL ')+n,x)
r=re.findall(r'TABLE chat (\d+) message (\d+) \| context (\d+) \| read (\d+) words, ([\d.]+) s, (\d+) words/s, (.*?) \| wrote (\d+) words, ([\d.]+) s, ([\d.]+) tok/s',t)
rule('all messages',[x[:2] for x in r]==[(a,b) for a,b in ('11','12','21','22','23','31','32')],len(r))
k={x[0]+x[1]:(int(x[2]),x[6]) for x in r}
rule('kind of reading',len(k)==7 and all(k[a][1]==w for a,w in (('11','8-bit bundle'),('21','normal math'),('22','six words a step'),('23','six words a step'),('31','8-bit bundle'))) and k['21'][0]<=16384<k['22'][0],k)
s=re.findall(r'CHECK state of chat (\d+) after \d+ messages, (\d+) words.*?from the kept state at (\d+) on: KL ([\d.-]+) nats, (.*?), gap ([\d.-]+): (PASS|FAIL)',t); rule('state past 16,384 words',len(s)==1 and s[0][0]=='2' and int(s[0][1])>16384 and s[0][6]=='PASS',s)
c=re.findall(r'CHECK chat 1 again as chat 3, message (\d): (bit for bit equal|not bit-equal), KL ([\d.-]+) nats, gap ([\d.-]+): (PASS|FAIL); answers (.*)',t); rule('second chat starts clean',c and c[0][0]=='1' and all(x[4]=='PASS' for x in c),c)
d=[float(x) for x in re.findall(r'MEASURED SPEC chat \S+ .*?tok/step=([\d.]+)',t)]; rule('drafts accepted in every answer',len(d)==len(r)>0 and all(x>1 for x in d),d); rule('program ended well','prefill comparison PASS' in t)
for x in r: print(f'MEASURED {x[0]}.{x[1]} context {x[2]:>6} read {x[3]:>5} words {x[4]:>6} s {x[5]:>5} words/s {x[6]:<17} wrote {x[7]:>4} {x[9]:>6} tok/s')
print('RESULT','PASS' if ok else 'FAIL'); sys.exit(not ok)
