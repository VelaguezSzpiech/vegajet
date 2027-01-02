# joint lossless prompt package on the 1fe basis: ms per 1,200-token prompt, history discount = lessons.credit (same function as the gate)
import sys
R='/srv/dev/projects/ds41-iq1m';sys.path[:0]=[R,R+'/gate',R+'/gate/math_engine']
from engine import lessons
def item(name,ms,mech,layers=1,margin=.8):
    c=ms*margin/.2;p=dict(impact=dict(path='prompt',rows=6,parts=[dict(op=name,block=['copy'],layers=layers,delta_us=c/layers,mechanism=mech)]))
    us,why=lessons.credit(p,slug='package-'+name,root=R);return us*.2,why
rows=[('engram by owner (8000)',40.6,['overlap','placement'],2),('score without dead waves (sim)',9.4,['less_work'],18),('handover layer 20 card to card',16.4,['host_copy'],1),('two chains + index_ahead (2100)',15,['second_queue'],20),('switch 4, index part',14,['parallelize','overlap'],4),('start of the prompt: threads, angles once',10,['parallelize','compute_once'],1)]
T=[0,0,0]
for n,ms,m,l in rows:
    if not ms: continue
    d,why=item(n.split()[0],ms,m,l);T[0]+=ms;T[1]+=ms*.8;T[2]+=d;print('%-42s %5.1f | with 20 %% margin %5.1f | after history %5.1f ms  %s'%(n,ms,ms*.8,d,'; '.join(w.split(': ')[1][:60] for w in why)))
print('SUM %.1f | %.1f | %.1f ms = %.0f us per six tokens (loop limit 1000, model error 152)'%(*T,T[2]/.2));print('prompt 1293.7 -> %.0f / %.0f / %.0f ms = %.0f / %.0f / %.0f tok/s'%tuple([1293.7-t for t in T]+[1.2e6/(1293.7-t) for t in T]))
