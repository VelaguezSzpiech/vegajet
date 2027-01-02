#!/usr/bin/env python3
import csv,statistics,collections,pathlib,re
base=pathlib.Path(__file__).resolve().parent
rows=collections.defaultdict(list)
with open('/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv') as f:
 for r in csv.DictReader(f):
  if r['context']!='118K' or r['drafts']!='0' or r['chats'] not in ['16','30']: continue
  k=r['kernel'].removeprefix('vj_q4_')
  if r['card']!='0' and not (k in ('gemv_m16_q8','set_rows') and r['card']=='1'):continue
  rows[int(r['chats']),k,int(r['groups'])].append(float(r['us']))
fc={}
for run in ('base','r1','head','rest','final'):
 path=base/('r3-'+run+'.log')
 if not path.exists():continue
 m=None
 for line in path.read_text().splitlines():
  if match:=re.search(r'^(?:b3|r3|rest3|h3|f3) (16|30) ',line):m=int(match[1])
  if match:=re.match(r'vj_q4_(\w+)\s+(\d+)\s+\d+\s+([0-9.]+)\s+\d+%',line):fc[m,match[1],int(match[2])]=float(match[3])
print('M\tkernel\tgroups\tMEASURED_us\tFORECAST_d6476e8ccf61_us\tgap_us\tforecast_error_pct\twithin_15%')
for (m,k,g),a in sorted(rows.items()):
 if not k.startswith(('gemv','hc_','router','head','norm','argmax','ple','mtp','out_rows','set_rows')):continue
 t=statistics.mean(a);b=fc.get((m,k,g));err=b/t-1 if b else None
 print(m,k,g,round(t,2),b or '-',round(t-b,2) if b else '-',round(err*100,1) if b else '-',('yes' if abs(err)<=.15 else 'no') if b else '-',sep='\t')
