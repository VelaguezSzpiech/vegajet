# Combine only synchronous sites, not per-card totals of waits. Scores and values are KV rank only.
from pathlib import Path
import csv, collections
p=Path('work')
c=collections.defaultdict(lambda:[0.,0.,0.])
for a in csv.DictReader(open('../../swarm/mri/trace_launches.csv')):
 if a['context']=='118K' and a['chats'] in ['16','30'] and a['drafts']=='0' and (int(a['layer'])%4==3 or a['part'] in ['linear state','linear out']):c[(int(a['chats']),a['part'],a['kernel'])][int(a['card'])]+=float(a['us'])
def measured(m,part,k):return c[m,part,'vj_q4_'+k]
def best(pattern,base):
 fits=[]
 for log in p.glob(pattern):
  txt=log.read_text()
  if 'TIME INVALID' in txt or 'SIMULATOR FAILED' in txt:raise RuntimeError(log)
  d={w[0]:float(w[3]) for line in txt.splitlines() if (w:=line.split()) and w[0].startswith('vj_q4_') and len(w)>4 and w[1].isdigit()}
  if 'vj_q4_'+base not in d:continue
  b=d.pop('vj_q4_'+base)
  for name,v in d.items():fits.append((b-v,b,v,name,log.name))
 if not fits:return
 delta,b,v,name,l=max(fits)
 print(f'{name} {l} FORECAST {b*10:.1f} -> {v*10:.1f} us Δ {delta*10:+.1f}')
 return b,v
for m in [30,16]:
 print('M',m)
 gain=0
 for part,k,pat in [('values','fixed_values',f'val10_{m}.log'),('scores','scores_four',f'score10*_{m}_16.log'),('full out','out_rows',f'out10_{m}_2048.log')]:
  pair=best(pat,k)
  if pair:gain+=max(0,pair[0]-pair[1])*10
 before=[sum(measured(m,part,k)[r] for part,k in [('full in','set_rows'),('full in','local_project'),('full store','kv_packed'),('full store','pool_packed'),('full store','query_packed'),('index scan','index_plane'),('select','select_cut')]) for r in range(3)]
 pairs=[best(f'scan10_{n}.log','index_plane') for n in ([8,14] if m==30 else [4,8])]
 print('MEASURED cumulative to scan-share entry',*[round(x,1) for x in before])
 if all(pairs):
  after=[b-10*(pairs[r==1][0]-pairs[r==1][1]) for r,b in enumerate(before)]
  gain+=max(0,max(before)-max(after))
  print('DERIVED gross bundle saving vs 350 us threshold',round(gain,1))
PYEND=0
