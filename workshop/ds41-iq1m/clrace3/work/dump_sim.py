import os,re,struct; os.chdir('/srv/dev/projects/ds41-iq1m/clrace3/work')
from ceil import *
with open('sim_texts.bin','wb') as f:
    f.write(struct.pack('i',len(T)))
    for n,t in T.items():
        a=t['a']; c=t['lin_conf'].astype('f4'); m=(t['lin_val'][:,:,0]-t['lin_val'][:,:,1]).astype('f4'); d=t['lin_id'][:,:,0].astype('i4')
        f.write(n.encode().ljust(16,b'\0')+struct.pack('ii',len(t['ids']),len(a))+t['ids'].astype('i4').tobytes()+a.astype('i4').tobytes()+d.tobytes()+c.tobytes()+m.tobytes())
D={r:[] for r in range(1,7)}
for log in ('v8ab1','exact9'):
    for l in open(f'cards/{log}.log',errors='replace'):
        m=re.search(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d+) keep=\d+ wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)',l)
        if m and int(m[3])>2 and 'shadow' not in m[1]: D[int(m[4])].append(float(m[6])+float(m[7])+.25)
with open('sim_costs.txt','w') as f:
    for r in D: f.write(' '.join([str(r),str(len(D[r]))]+['%.3f'%x for x in D[r]])+'\n')
