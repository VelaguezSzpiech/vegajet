import json
def read(p):
 m={}; reps={}; walls={}
 for line in open(p).read().replace('}{"turn":','}\n{"turn":').replace('}NANO_METRICS','}\nNANO_METRICS').splitlines():
  if line.startswith('BEGIN '):_,n,t=line.split();m[n,t]=[]
  if line.startswith('NANO_METRICS '):
   r=json.loads(line.split(' ',1)[1])
   if r['prompt']>200000:m[n,t].append(r)
  if line.startswith('{"turn":'):
   x=json.loads(line)
   if x['i']!=10:reps[str(x['size']),str(x['turn']),x['i']]=x
  if line.startswith('END '):walls[n,t]=float(line.split()[4])
 return m,reps,walls
a,b,c=read('../banked/pi.log')
d,e,f=read('facts.log')
for n in ('8','10'):
 k=n,'2'
 print('prior',n,sum(r['generated']for r in a[k]),sum(r['visible']for r in a[k]),c[k])
 if k not in d:continue
 print('now',n,*[sum(r[q]for r in d[k])for q in ('generated','visible','thinking','prose')],f.get(k))
 for i in range(int(n)):
  key=(*k,i)
  if key not in e:continue
  t=e[key]
  z=[r for r in d[k]if r['prefix'][:40] in t['sample']]
  if len(z)!=1: print('unmatched',i,t['sample'][:36]);continue
  r=z[0];print(i,t['topic'],r['lane'],r['thinking'],r['prose'],r['visible'],r['generated'],b[key]['sha']==t['sha'],[(o['generated'],o['visible'])for o in a[k]if o['prompt']==r['prompt']])
