# stalls.py LOG...   table of simstall's accounts, share of all SIMD time
import sys,re
N={10:'issue 4 cycles',11:'issue 1.06',1:'instr before',14:'wait scalar load',6:'wait LDS',5:'wait memory',4:'after scalar load issue',9:'scalar',8:'branch',2:'after LDS issue',7:'waitcnt, no wait',3:'after load issue',12:'SIMD empty at end',0:'start'}
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith('STALL'):
            q=l.split(); k=dict(zip([*range(13),14],map(float,q[4:])))
            if float(q[3])>15: print(q[1],q[2],'groups',q[3],'us |',', '.join('%s %.1f'%(N[i],100*k[i]) for i in N if k[i]>=.0005))
