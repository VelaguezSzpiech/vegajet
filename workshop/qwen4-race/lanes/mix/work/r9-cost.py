# Read only: compare current PLE shape costs and quantify input sector traffic.
import csv,collections
rows=collections.defaultdict(list)
with open('/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv') as f:
 for r in csv.DictReader(f):
  if r['context']!='118K' or r['drafts']!='0' or r['chats'] not in ['30','16']: continue
  if r['part']=='ngram' and r['kernel']=='vj_q4_mix_bf16_16':rows[int(r['chats']),int(r['card'])].append(float(r['us']))
for m in (30,16):
 n=((m+15)//16)*16
 payload=(8192+2048)//16*n*2048*4
 print('M',m,'MEASURED per rank us',*[round(sum(rows[m,c]),2) for c in range(3)])
 print('DERIVED repeated input bytes',payload,'sector demand',2*payload,'original bytes',m*8192,'us if all repeated 64-byte sectors miss at 842GB/s',round(2*payload/842000,2))
