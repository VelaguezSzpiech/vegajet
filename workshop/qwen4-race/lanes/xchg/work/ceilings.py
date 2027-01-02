# Reject bandwidth-only state tuning or naively forwarding lossless sums before building.
import csv
parts=list(csv.DictReader(open('../../swarm/mri/trace_parts.csv')))
for n in (16,30):
 step=[p for p in parts if p['context']=='118K' and p['chats']==str(n) and p['drafts']=='0']
 lin=next(float(p['critical_path_us']) for p in step if p['part']=='linear state')
 state=2*4*128**2*12*n
 # at least QKV+gate, 3 previous conv slots plus one current, result Q8 and scales/sums
 aux=(3072*4*5+1536*4+1536+48*8)*n
 print('rows',n,'measured linear',lin,'bytes/layer',state,'aux',aux,'state @842',round(state/842000,2),'with aux @842',round((state+aux)/842000,2))
 print('necessary GB/s for 350us',round(30*(state+aux)/(lin-350)/1000,2),'max gap @842 us',round(lin-30*(state+aux)/842000,2))
 print('if only state reads/writes reach HBM: necessary GB/s',round(30*state/(lin-350)/1000,2),'gap at 90% us',round(lin-30*state/(.9*842000),2))
 # DRAM+link split, incl. measured incremental split overhead
 if n==30:
  old=4017.5; fp16=3155.7; wire=n*2048*2/6500*80; print('forward exact sum via split (optimistic, no extra packing time)')
  for b in (18,19,20,21,22,23,24,32):print('bits incl. escape overhead',b,'delta us',round(old-fp16-wire*(b/16-1),2))
