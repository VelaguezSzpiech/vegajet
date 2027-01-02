# Read-only category audit. Do not equate rank totals with a critical path.
import csv,collections
s=collections.Counter(); counts=collections.Counter(); source='/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv'
with open(source) as f:
 for r in csv.DictReader(f):
  if r['context']!='118K' or r['drafts']!='0' or r['chats'] not in ['16','30']:continue
  k=r['kernel'].removeprefix('vj_q4_')
  if not k.startswith(('mix_late','hc_down_quarter','set_rows','router_logits','router_topk','plan8')):continue
  key=int(r['chats']),int(r['card']),r['part'],k
  s[key]+=float(r['us']); counts[key]+=1
print('M\tcard\tlabel\tkernel\tcount\tMEASURED_us')
for k in sorted(s):print(*k,counts[k],f'{s[k]:.2f}',sep='\t')
