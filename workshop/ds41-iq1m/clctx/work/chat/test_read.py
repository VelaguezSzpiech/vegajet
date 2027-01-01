# test_read.py : read_chat.py and answers.py on made-up logs in the print formats of iq_chat_run.hpp. No measurement in here.
import subprocess,tempfile,os
def log(**k):
    o=['MEASURED CHAT CHECK rule 1 handover %s, rule 2 rounding PASS (rows 1.10e-02 apart, limit 5e-02; six words\' first word 0.000 below the best, limit 0.5)'%k.get('hand','PASS')]
    c=[(1,1,1200,1200),(1,2,1700,300),(1,3,1931,31),(2,1,2900,2900),(2,2,4400,1300),(2,3,4622,22),(3,1,1200,1200)]
    for a,b,x,n in c[:k.get('n',7)]:
        how='six words a step' if a==3 else k.get('late','normal math') if x>4096 else '8-bit bundle'
        o.append(f'MEASURED SPEC chat m prompt={x} tokens=200 steps=90 raw=1 tok/step={k.get("ts",2.2):.3f} ms/token=1.0 tok/s=1.0\nSPEC DIAG chat: opt_m1=0x7422000df597ffa opt_m6={k.get("m6","0x476228125f5b5ffa")} ordered=1')
        o.append(f'MEASURED CHAT {a} answer {b}: 3 words in 1.000 s = 3.0 tok/s, 1 drafts, ended by itself; words 20 21 1')
        o.append(f'MEASURED CHAT TABLE chat {a} message {b} | context {x} | read {n} words, 1.00 s, 1 words/s, {how} | wrote 200 words, 2.00 s, 100.0 tok/s')
    for a in (1,2): o.append(f'MEASURED CHAT CHECK state of chat {a} after 3 messages, 2000 words, against the whole text read at once with normal math: KL 0.00100 nats, same next word, gap 0.000: {k.get("state","PASS")}')
    o.append(f"GU_DEAL ran launches=1 old kernels=1 rows={k.get('gu',3)} switch=gudeal\nDOWN_TOKS ran launches=1 other new=1 old kernel=1 rows=3 switch=downtoks")
    o.append('prefill comparison %s '%k.get('end','PASS')); return '\n'.join(o)+'\n'
def rc(p,t,py='python3'):
    with tempfile.NamedTemporaryFile('w',suffix='.log',delete=False) as f: f.write(t)
    r=subprocess.run([py,'-B',p,f.name],capture_output=True,text=True); os.unlink(f.name); return r
r=rc('read_chat.py',log()); assert r.returncode==0,r.stdout+r.stderr
for k in (dict(hand='FAIL'),dict(n=6),dict(late='8-bit bundle'),dict(ts=1.0),dict(state='FAIL'),dict(end='FAIL'),dict(m6='0x20005f5b5ffa'),dict(gu=1)):
    x=rc('read_chat.py',log(**k)); assert x.returncode==1 and 'RESULT FAIL' in x.stdout,(k,x.stdout+x.stderr)
a=rc('answers.py',log(),'/srv/dev/opt/venvs/ds41-ref/bin/python3'); assert a.returncode==0 and a.stdout.count('== chat')==7,a.stderr
print('PASS reader: good log accepted, 8 of 8 bad logs refused, 7 answers as text')
