# replay ops5 with constants: SETS on the command line; prints sim/card per launch
import sys,glob,re; sys.path.insert(0,'/srv/dev/projects/irongate/simdev'); import card
D='/srv/dev/projects/ds41-iq1m/clrule/work/ops6/'
sys.argv,P=[sys.argv[0],D+'sim.log'],[{}]+eval(sys.argv[1])
card_us=[float(m[1]) for l in open(D+'../cards/ops6.log') if (m:=re.search(r'fma\s+([\d.]+) us',l))]; names=[m[1] for l in open(D+'../cards/ops6.log') if (m:=re.search(r'MEASURED (.*? fma)',l))]
F=sorted(glob.glob(D+"tr/*.trc"))[:40]; names=names[:len(F)]; card_us=card_us[:len(F)]
import os,numpy as np; R=[]
W=os.environ.get('SKIP','').split(',') if os.environ.get('SKIP') else []
for f,n,u in zip(F,names,card_us):
    if any(w in re.sub(' +',' ',n) for w in W): continue
    r=[y['us']/u for y in card.Stored(f).play(P)]; R.append(r); print('%-46s %8.1f '%(re.sub(' +',' ',n),u),' '.join('%5.2f'%x for x in r),flush=True)
print('mean error %                                           ',' '.join('%5.1f'%x for x in 100*np.abs(np.array(R)-1).mean(0)))
for k,p in enumerate(P): print(k,p)
