import collections,csv,re,statistics,pathlib
root=pathlib.Path(__file__).parent
rows=collections.defaultdict(list)
with open('/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv') as f:
 for r in csv.DictReader(f):
  if r['context']!='118K' or r['drafts']!='0' or r['chats'] not in ('16','30'): continue
  k=r['kernel'].removeprefix('vj_q4_')
  if r['card']!='0' and not (k=='gemv_m16_q8' and r['card']=='1' or k=='set_rows' and r['card']=='1'):continue
  rows[int(r['chats']),k,int(r['groups'])].append(float(r['us']))
fc={}
for file in ('rest.log','head2.log','c.log','router.log','hc.log','final.log'):
 m=None
 for line in (root/file).read_text().splitlines():
  if x:=re.search(r'\bM=(16|30)\b',line):m=int(x[1])
  if not (x:=re.match(r'vj_q4_(\w+)\s+(\d+)\s+\d+\s+([0-9.]+)\s+\d+%',line)):continue
  g=int(x[2]);k=x[1];t=float(x[3]);fc[m,k,g]=t
print('M\tkernel\tgroups\tMEASURED_us\tFORECAST_us\tgap_us\tratio')
for (m,k,g),a in sorted(rows.items()):
 if not k.startswith(('gemv','hc_','router','head','norm','argmax','ple','mtp','out_rows','set_rows')):continue
 t=statistics.mean(a);b=fc.get((m,k,g))
 print(m,k,g,round(t,2),b,round(t-b,2) if b else '-',round(t/b,2) if b else '-',sep='\t')
