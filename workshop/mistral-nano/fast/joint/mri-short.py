import json,sys,collections
from pathlib import Path
w=Path(sys.argv[1])
m=json.loads((w/'MRI.json').read_text())
k=sorted(set.union(*(set(d)for d in m.values())))
groups={'dense':['short_set','tile2d','once_strip4','once_strip8','roll_strip4','slim_down4'],'collapse':['collapse'],'experts':['compact_down','moe_down'],'recurrent':['recur_lanes_large'],'mix':['write_mix','ar_mix_fast_m','row_mix','write_mix_fast_m','ar_mix','ar_mix_fast','ar_mix_m'],'route':['stage1_quick','stage1_lanes_large','stage2_lanes_large','ep','group','pick_group'],'latent':['moe_up','up_lat_fast_m4','up_lat_fast_m8'],'scan':['block_score','packed_score'],'select':['idx_prep','vote_blocks','merge_blocks','write_blocks','block_remap','idx_score','idx_select','idx_score_lanes','idx_select_lanes'],'attention':['attn_chunk','attn_merge','attn_chunk_lanes','attn_merge_lanes','full_chunk'],'norm':['norm64','norm3072','layernorm','quant'],'host':['host']}
groups['other']=[x for x in k if x not in sum(groups.values(),[]) and x!='TOTAL']
groups['TOTAL']=['TOTAL']
def values(s,a,v):return [sum(m[f'{s}/{a}'].get(x,{}).get(str(i),0)for x in v)for i in [1,4,8,12]]
def fmt(s,a,v):return '/'.join(f'{x:.2f}' for x in values(s,a,v))
with (w/'Grouped.md').open('w')as f:
 print('# Grouped MRI\n\nDERIVED in milliseconds. Each cell gives M1, M4, M8, M12. The complete ungrouped ledger is in [MRI.md](MRI.md).\n',file=f)
 print('| Group | 8K copy | 8K strip | 1M copy | 1M strip |\n|---|---|---|---|---|',file=f)
 for g,v in groups.items():
  print('|',g,'|',' | '.join(fmt(s,a,v)for s in (8192,1047552)for a in ['copy','strip']),'|',file=f)
 print('\n## Kernel names in each group\n',file=f)
 for g,v in groups.items():print('-',g,'includes',', '.join(i for i in v if i in k),file=f)
 for s in (8192,1047552):
  for a in ('copy','strip'):
   assert all(abs(t-y)<1.e-5 for t,y in zip(values(s,a,groups['TOTAL']),values(s,a,sum(list(groups.values())[:-1],[]))))
