import re
from statistics import median as md
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'pass.py')).read().split("for a,p,S in R:")[0].replace("sys.argv[1:3]","('/srv/dev/projects/ds41-iq1m/clprefill/work/cards/draft1m.log','1047744')"))
ref={(new,r):md([z[3]-z[6] for q in idx for z in R[q][2] if z[1]==r]) for new,idx in((1,(3,)),(0,(1,4))) for r in range(1,7) if [1 for q in idx for z in R[q][2] if z[1]==r]}
ref[1,5]=27.0
for q in(1,2,3,4):
    t=0; print(q,R[q][0]); line=[]
    for z in R[q][2]:
        ex=z[3]-z[6]-ref[int(q in(2,3)),z[1]]; line.append(f'{t/1e3:.2f}s:{z[1]}:{ex:+.1f}'); t+=z[2]
    print('  '+' '.join(line)); print('  pass wall',round(t/1e3,2),'s; steps over +0.8 ms:',sum(float(x.split(':')[2])>0.8 for x in line),'of',len(line))
t=0
