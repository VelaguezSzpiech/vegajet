from collections import defaultdict, Counter
from statistics import median,mean
import json
rounds=defaultdict(list);res=defaultdict(list)
phase=None
def add():
 global entry
 if entry['width']:rounds[case].append(entry)
 entry=Counter()
entry=Counter()
for line in open('facts.log'):
 if line.startswith('KA '):print(line.strip())
 if line.startswith('CASE '):
  add()
  case=tuple(map(int,line.split()[1:]))
 if line.startswith('PART '):
  _,p,m,ms,*data=line.split()
  if p in 'VD' and entry['width']:add()
  if p=='V':entry['width']=int(m)
  if p=='D':entry['draftrows']+=int(m);entry['calls']+=1
  entry[p]+=float(ms)
  for kv in data:
   k,v=kv.split('=')
   entry[p+' '+k.split('/')[0]]+=float(v)/1000
 if line.startswith('VJ_M5N_RESULT '):
  res[case].append(json.loads(line.split(' ',1)[1]))
add()
for case,rr in rounds.items():
 n,k=case
 v=res[case]
 full=[r for r in rr[1:] if (r['width']==n if not k else r['draftrows']==n and (k==1 or r['width']==2*n))]
 if not full: continue
 avg=Counter()
 for r in full:avg.update(r)
 for key in list(avg):avg[key]/=len(full)
 print('case',case,'samples',len(full),'width draftCalls draft verify commit',*[round(avg[z],5) for z in ('width','calls','D','V','C')], 'wall',round(sum(avg[z]for z in 'DVC'),4))
 if v:
  print('decode',round(median(1000*(len(z['ids'])-1)/z['decode_ms'] for z in v),3),'yield',round(sum(len(z['ids'])-1 for z in v)/sum(sum(z['k_hist'])for z in v),4),'accepts',sum(z['accepted']for z in v),'drafts',sum(z['drafted']for z in v))
 if k==3:
  for key,val in sorted(avg.items()):
   if ' 'in key:print(key,round(val,5))
  for p in 'DV':print('span',p,round(sum(v for key,v in avg.items() if key.startswith(p+' ')),5))
