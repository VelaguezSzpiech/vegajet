"""Generate a read-only summary from the frozen rates, timings and hardware receipts."""
import json,re,statistics,collections
from pathlib import Path
w=Path(__file__).absolute().parent;b=w.parent
def load(f):return json.loads((b/f).read_text())
def table(f):
 for l in (b/f).read_text().splitlines():
  if '|' in l: yield [x.strip()for x in l.strip('|').split('|')]
def fmt(r):return ' / '.join(f'{v:.1f}' for v in r)
def ms(d):
 if d=='—':return 'No pair'
 return ' → '.join(f'{float(i)/1000:.2f}' for i in d.split(' (')[0].split(' → '))
tasks=('prose','code','edit')
lines=['# Mistral 5 Nano results on three MI50s','','## Visible output and time to answer','',
'MEASURED. Rates are per chat, in prose / code / edit order. Greedy original weights, 256 visible tokens, first excluded. Each timing includes host work and excludes cooling before the turn. All Fast readers used a shared document with private prompts. The ten-slot service used its own shared document. 8K means 8,192 in Fast and 8,160 in the ten-slot comparison. 250K means 249,984 and 1M means 1,047,552. Each chat needs space for its answer.',
'',
'The last columns are a separate test of coding and editing requests using the model’s native reasoning markers. Seconds to the first visible token and to the end of the answer are means over matched pairs reaching EOS in both arms. Lower is better. The columns compare scale 0 → scale 0.85 on one resident service. Counts use only the completed pairs. Golden services have no adapter.','',
'| Chat count | Prefix | Profile | Median visible tok/s | Slowest visible tok/s | First visible s | Complete s | Pairs |',
'|---:|---|---|---|---|---:|---:|---:|']
rates={};times={};rounds={};fixed={}
for path in ('path-b','path-c'):
 for r in table(path+'/MEASURED.md'):
  if len(r)==14 and r[0].isdigit() and r[3]in ('pathb','turbo','tail10') and r[2]in tasks:
   c=int(r[1]);n=int(r[0]);a=r[3]
   name={'pathb':'Fast Q8','turbo':'Fast Turbo','tail10':'Fast Max'}[a]
   rates.setdefault((c,n,name),{})[r[2]]=(float(r[5]),float(r[6]))
   rounds[c,n,name,r[2]]=[float(x) for x in r[8:12]]
  if len(r)==6 and r[0]in ('pathb','turbo','tail10') and int(r[1])in (1,4,8,12):fixed[r[0],int(r[1])]=r[2:]
for r,v in load('path-a/timing.json')['direct']:
 a,n,c,t=r
 z={'fast':'Fast Q8','turbo':'Fast Turbo','max':'Fast Max'}[a]
 if c in (1,2) and n==249984:
  assert all(q['visible']==q['generated']==256 for q in v)
  rates.setdefault((c,n,z),{})[t]=(statistics.median(q['tokens_s']for q in v),min(q['tokens_s']for q in v))
for r in table('path-a/TTA.md'):
 if r[0]not in ('fast','turbo','max'):continue
 a={'fast':'Fast Q8','turbo':'Fast Turbo','max':'Fast Max'}[r[0]]
 times[int(r[2]),int(r[1]),a]=(ms(r[6]),ms(r[7]),r[3])
for r in table('swarm4/Scoreboard.md'):
 if not r[0].startswith(('Staged ','Golden ')):continue
 if len(r)==7 and ' / 'in r[3]:
  rates[int(r[2]),int(r[1]),r[0]]={t:tuple(map(float,x.split(' / ')))for t,x in zip(tasks,r[3:6])}
 if len(r)==9 and '→'in r[3]:
  times[int(r[2]),int(r[1]),r[0]]=(ms(r[6]),ms(r[7]),r[4])
picked={1:'Fast Q8',2:'Fast Turbo',4:'Fast Max'}
def row(c,n,a):
 pref={8192:'8K',8160:'8K',249984:'250K',1047552:'1M'}[n]
 med=[rates[c,n,a][t][0]for t in tasks];slow=[rates[c,n,a][t][1]for t in tasks]
 assert all(x>0 and y<=x for x,y in zip(med,slow))
 fv,tta,pairs=times.get((c,n,a),('—','—','—'))
 return f'| {c} | {pref} | {a} | {fmt(med)} | {fmt(slow)} | {fv} | {tta} | {pairs} |'
for c in [1,2,4,8,10]:
 for n in ([8192,249984,1047552] if c in (1,2)else [8192,249984] if c==4 else [8160,249984]):
  for a in ([picked[c]]if c<8 else ['Golden Q8','Staged Q8','Staged Turbo','Staged Max'] if n==8160 else ['Golden Q8','Golden Turbo','Staged Q8','Staged Turbo','Staged Max']):
   lines.append(row(c,n,a))
lines+=['','At 1M, both Fast comparisons are code-only with no hidden thought on either side. Both base edit requests ran out of budget with no visible answer. Concise finished them in 1.678 and 2.495 seconds. There were 15 completed Fast pairs out of 20. The staged ten-slot test capped at 732 tokens. At 250K the staged Q8 baseline had no complete answer in 8 or 10 slots. Concise completed 5/8 and 6/10 respectively. The 250K Max times are for only 3/8 and 4/10 pairs. See the linked logs for all caps.','',
'The 1M endpoint is unsupported at C4, C8 or C10. Golden Turbo at 8K was outside the measured ten-slot set. Fast 250K C1 and C2 come from the Track 3 direct controls. All other Fast rates come from Tracks 1–2.','',
'## Additional Fast measurements','',lines[8],lines[9]]
for c,n,a in sorted(rates):
 if c<=4 and a!=picked[c]:lines.append(row(c,n,a))
lines+=['','## Fixed continuation and context growth','',
'MEASURED in ms per step. Growth is DERIVED from the unrounded step times. For example, Turbo M12 uses 12.818140 and 14.555607 ms, giving 13.55475%. The limit was 5%.','',
'| Target | M | 8K | 250K | 1M | 8K to 1M |','|---|---:|---:|---:|---:|---:|']
assert len(fixed)==12
for a in ('pathb','turbo','tail10'):
 for m in (1,4,8,12):
  name={'pathb':'Fast Q8','turbo':'Fast Turbo','tail10':'Fast Max'}[a]
  lines.append('| '+name+' | '+str(m)+' | '+' | '.join(fixed[a,m])+' |')
lines+=['','## Why the speed targets were missed','','DERIVED. A higher number of accepted tokens per round, a faster verifier, or both are necessary. The required rates use the original minimum goal times the measured total round cost. Per-round medians can differ slightly from a ratio of overall medians.','',
'| Chats | Longest tested | Work | Median / slowest | Target | Tokens/round | Needed | Verify / draft / host ms |','|---:|---|---|---|---:|---:|---:|---|']
for c,n in [(1,1047552),(2,1047552),(4,249984)]:
 a=picked[c]
 for t,goal in zip(tasks,{1:[220,300,400],2:[190,240,300],4:[160,200,240]}[c]):
  med,slow=rates[c,n,a][t]
  kept,*cost=rounds[c,n,a,t]
  length='1M' if c in (1,2)else '250K'
  lines.append(f"| {c} | {length} | {t} | {med:.1f} / {slow:.1f} | {goal} | {kept:.3f} | {sum(cost)*goal/1000:.3f} | "+' / '.join(f"{z:.3f}"for z in cost)+' |')
lines+=['','The two-chat slowest-to-median limit of 3% missed on code and edits at 1M. Both fixed-width and speculative wall rates count private timing. No settings from the failed QAT trial are used here.','',
'Evidence in the Fast build folder includes path-b/MEASURED.md, path-c/MEASURED.md, path-a/TTA.md, path-a/timing.json, swarm4/Scoreboard.md, spec5/Scoreboard.md and spec5/control-check.md.']
(w/'Scoreboard.md').write_text('\n'.join(lines)+'\n')
print('Summary',len(rates),'rate rows,',len(times),'time-to-answer rows')
