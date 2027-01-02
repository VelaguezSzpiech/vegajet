# Keep logical ranks and all summation arithmetic. Move the last producer to an x16 port.
import csv
from collections import defaultdict
rows=list(csv.DictReader(open('../../swarm/mri/trace_layers.csv')))
for n in (16,30):
 h=n*4128/6500
 a=defaultdict(list)
 for r in rows:
  if (r['context'],r['chats'],r['drafts'])!=('118K',str(n),'0') or not r['part'].startswith('exchange'): continue
  dur=[float(r[f'card{i}_us']) for i in range(3)]
  # arrivals relative to the latest rank: compare exchanges in the SAME layer.
  arrival=[min(dur)-x for x in dur]
  def wire(x8):
   x,y=sorted(arrival[i] for i in range(3) if i!=x8)
   # x8 Tx, x8 Rx with two sequential peers, x16 total Tx and Rx lower bounds.
   return max(arrival[x8]+2*h,max(x+h,y)+h,y+h,0+h)
  kind='experts' if 'experts' in r['part'] else 'full' if int(r['layer'])%4==3 else 'linear'
  a[kind].append([wire(1)-wire(0),wire(1)-wire(2)])
 for k,v in a.items(): print(n,k,len(v),'old vs x8 rank 0/2',*[round(sum(c),2) for c in zip(*v)])
 print(n,'total optimistic savings us',*[round(sum(c),2) for c in zip(*(a['linear']+a['full']+a['experts']))])
