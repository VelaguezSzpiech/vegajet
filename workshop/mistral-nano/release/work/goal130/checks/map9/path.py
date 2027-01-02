from pathlib import Path
import collections,statistics,sys
W=Path(__file__).resolve().parents[2]
path=W/(sys.argv[1]+'.log')
counts=collections.Counter()
times=collections.defaultdict(collections.Counter)
span={}
tags={'dense':'tile2d norm64 ep fmv collapse','ar':'row_mix row_mix_i8','moe':'group pick stage1_lanes_large compact_up compact_down','index':'block_remap packed_score stacked_select','attn':'full_chunk attn_merge_lanes','other':'argmax_final argmax_part embed recur_lanes_large write_mix_fast_m'}
cat={v:k for k,raw in tags.items() for v in raw.split()}
for l in path.open():
 f=l.split()
 if not f:continue
 if f[0]=='CLOCKS':side=int(f[1])
 if l.startswith('ARM profile'):
  m=int(f[2].split('=')[1]);assert f[3]=='steps=12'
 if l.startswith('path rank'):
  rank=int(f[2].strip(':'));key=side,m,rank
  if f[2].endswith(':'):
   assert key not in span
   span[key]=(float(f[4]),float(f[9]),int(f[11].strip('(')));continue
  name=f[3].split('/')[0].removeprefix('vj_m5n_')
  if name.startswith('row_mix'):assert name==('row_mix' if side==1 else 'row_mix_i8')
  counts[key]+=int(f[4]);times[key][cat[name]]+=float(f[6])
for key,(duration,idle,n) in span.items():
 if counts[key]==n:
  assert n==6840 and abs(sum(times[key].values())+idle-duration)<3,(key,times[key],span[key])
  print(*key,'dense AR MoE index attention other span',*(round(times[key][k]/12000,5) for k in tags),round(duration/12000,5))
if 'FINISH paused' in path.read_text():
 assert len(span)==12 and all(counts[k]==v[2] for k,v in span.items())
 print('PASS 12 rank profiles, 82,080 stages reconciled to measured span with idle gaps')

