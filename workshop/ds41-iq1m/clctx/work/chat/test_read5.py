# test_read5.py: read_quality.py and read_long.py on made-up logs, and that planted faults do not pass
import random,subprocess,sys,tempfile,os
W=os.path.dirname(os.path.abspath(__file__)); T=[l.split()[0] for l in open(W+'/quality.txt')]; bad=0
def go(script,text):
    with tempfile.NamedTemporaryFile('w',delete=False) as f: f.write(text)
    r=subprocess.run(['python3','-I',W+'/'+script,f.name],capture_output=True,text=True); os.unlink(f.name); return (r.stdout+r.stderr).strip().split('\n')[-1],r.returncode
def q(loss=0.,ratio=1.2,one=0.,texts=T,cut=False,seed=3):
    g=random.Random(seed); o=''
    for t in texts:
        b=.0025*2.7**g.gauss(0,.6)
        for a in('normal','bundle','nudge'):
            k=0 if a=='normal' else b*(ratio*2.7**g.gauss(0,.25) if a=='bundle' else 1); sh=0 if a!='bundle' else loss+(one if t==T[2] else 0)
            for i in range(81 if not cut else 80): p=3+g.gauss(0,1); o+=f'P\t{t}\t{a}\t{i}\t{k:.7f}\t{5 if i<80 else -1}\t{p:.6f}\t{p+sh+(g.gauss(0,(2*k)**.5) if k else 0):.6f}\t7\t7\t0.0\n'
            o+=f'D\t{t}\t{a}\t{g.randint(38,42)}\t96\t123\n'
        o+=f'E\t{t}\n'
    return o
# One made-up set says little: a harmless one can fail by chance (seed 3 does, one text +0.0206 at 3 sigma). So 60 seeds each, bounds written before counting: harmless passes mostly, harmful never.
for n,a,good in (('harmless',{},lambda c:c>=48),('loss +0.03',dict(loss=.03),lambda c:c==0),('KL x4',dict(ratio=4),lambda c:c==0),('one text +0.2',dict(one=.2),lambda c:c==0)):
    o=[go('read_quality.py',q(seed=i,**a))[0] for i in range(60)]; c=o.count('RESULT PASS'); bad+=not good(c); print('ok  ' if good(c) else 'FAIL',n,'-> 60 seeds:',{k:o.count(k) for k in sorted(set(o))})
for n,x,w in (('loss +0.03',q(loss=.03),'RESULT FAIL'),('KL x4',q(ratio=4),'RESULT FAIL'),('one text +0.2',q(one=.2),'RESULT FAIL'),('six texts',q(texts=T[:6]),'RESULT NOT DECIDED'),('13 texts',q(texts=T[:13]),'so far'),('a row missing',q(cut=True),'damaged'),('text twice',q()+q(texts=T[:1]),'damaged')):
    l,c=go('read_quality.py',x); ok=w in l and c!=0; bad+=not ok; print('ok  ' if ok else 'FAIL',n,'->',l)
def L(state='PASS',clean='PASS',kind='six words a step',ctx=16589):
    r=[(1,1,1200,'8-bit bundle'),(1,2,1601,'8-bit bundle'),(2,1,15988,'normal math'),(2,2,ctx,kind),(2,3,16725,'six words a step'),(3,1,1200,'8-bit bundle'),(3,2,1601,'8-bit bundle')]
    return ''.join(f'MEASURED SPEC chat x prompt=1 tokens=99 steps=40 raw=1 tok/step=2.475 ms\nMEASURED CHAT TABLE chat {a} message {b} | context {c} | read 300 words, 1.00 s, 300 words/s, {d} | wrote 99 words, 1.00 s, 99.0 tok/s\n' for a,b,c,d in r)+f'MEASURED CHAT CHECK state of chat 2 after 3 messages, 16725 words, against the whole text read at once with normal math from the kept state at 12288 on: KL 0.00100 nats, same next word, gap 0.000: {state}\nMEASURED CHAT CHECK chat 1 again as chat 3, message 1: bit for bit equal, KL 0.00000 nats, gap 0.000: {clean}; answers the same words\nprefill comparison PASS\n'
for n,x,w in (('good',L(),0),('state',L(state='FAIL'),1),('clean',L(clean='FAIL'),1),('tiles behind the border',L(kind='normal math'),1),('border not passed',L(ctx=16300),1),('no end',L().replace('comparison PASS',''),1)):
    l,c=go('read_long.py',x); ok=c==w; bad+=not ok; print('ok  ' if ok else 'FAIL','long',n,'->',l)
print('ALL PASS' if not bad else 'FAIL'); sys.exit(bad!=0)
