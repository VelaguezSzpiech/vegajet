#!/usr/bin/env python3
"""Read D's approved paired screen. Wall, total reading and cold switches separately."""
import json,pathlib,re,statistics
base=pathlib.Path(__file__).resolve().parents[2]/'spd/work'
logs=base/'cards'
records=[]
for tag,way,batches in [('P-A1',26,121),('P-B1',31,61),('P-A2',26,121)]:
 log=(logs/f'{tag}.log').read_text(errors='replace')
 assert (base/f'{tag}.rc').read_text().strip()=='0' and 'SPRINT PASS' in log
 assert 'PREINTERVAL' not in log and 'PRESTAMP' not in log
 t=re.findall(r'PROMPT case ask-[a-f0-9]+: 7702 tokens, way (\d+), (\d+) batches: switch ([.\d]+) ms, reading ([.\d]+) ms \(waited for rows ([.\d]+)\), switch back ([.\d]+) ms',log)
 assert len(t)==1 and list(map(int,t[0][:2]))==[way,batches]
 begin,read,rows,end=map(float,t[0][2:]);ms=re.findall(r'"prompt_tokens": 7702, "completion_tokens": 745, "reused_tokens": 0, "prompt_ms": (\d+)',log)
 assert len(ms)==1;wall=int(ms[0]); rec=dict(case=tag,way=way,batches=batches,first=begin,read=read,rows=rows,last=end,wall=wall,other=round(wall-begin-read-end,2),read_tps=round(7702000/read,3),fresh_tps=round(7702000/wall,3));records.append(rec);print(json.dumps(rec))
for k in ('read','wall'):
 a,x,b=[r[k]for r in records];m=(a+b)/2
 print(k,'mean A minus B ms',round(m-x,2),'min delta',round(min(a,b)-x,2),'% time saved',round(100*(m-x)/m,3),'% faster',round(100*(m/x-1),3))
 assert min(a,b)-x>=600
print('PASS timing threshold (D independently verifies IDs + hashes, recall and telemetry)')
