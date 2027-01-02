from pathlib import Path
import csv, collections, re
w=Path(__file__).parent
p=w.resolve().parents[2]/'swarm/mri'
a=collections.defaultdict(float);n=collections.defaultdict(float)
for r in csv.DictReader(open(p/'trace_launches.csv')):
    if r['context']!='118K':continue
    if r['kernel']=='vj_q4_moe_plan' and r['drafts']=='0' and r['chats'] in ('16','30') and int(r['layer'])<40:
        k='plan',int(r['chats'])
    elif r['kernel']=='vj_q4_head_signed8' and r['layer']=='40':
        k='tail_probe',int(r['groups'])
    else: continue
    a[k]+=float(r['us']);n[k]+=float(r['launches'])
print('MEASURED 118K weighted us/launch (all cards, exclude stamp)',{k:round(a[k]/n[k],3) for k in a})
for line in (w/'redo.log').read_text().splitlines():
    fields=line.split()
    if 'TIME INVALID' in line:print(line);break
    if len(fields)==3 and fields[1] in ('plan','tail_probe'):
        ver,op,m=fields;m=int(m); key=(op,m if op=='plan' else 64*((m+7)//8))
    if not line.startswith('vj_q4_'):continue
    t=float(fields[3]);calls=int(fields[2]);desc='no matching group count'
    if n[key]>0:
        ref=a[key]/n[key];gap=100*(t/ref-1);desc='MEASURED %.2f gap %+.2f%% %s'%(ref,gap,'within 15%' if abs(gap)<=15 else 'outside 15%')
    print(ver,op,m,'FORECAST us/launch',t,'calls',calls,desc)
