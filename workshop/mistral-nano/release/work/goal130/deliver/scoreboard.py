"""Write the selected three-card scorecard from raw per-request counters, excluding incomplete turns."""
import os,json,statistics as st,sys,collections as c
from pathlib import Path
w=Path(os.environ['W']);d=w/'deliver'
sys.path.insert(0,os.environ['T'])
from nano import Tekken,TOKENIZER
from swarm_score import score
tok=Tekken(TOKENIZER);arm=None
def groups(log):
 rows=[];arm=None
 for l in log.open():
  if l.startswith('ARMGO '):
   assert not rows
   arm=list(map(float,l.split()[1:]))
  if arm and l.startswith('VJ_M5N_RESULT '):
   rows.append(json.loads(l.split(' ',1)[1]))
   if len(rows)==10:
    yield arm,sorted(rows,key=lambda r:r['id'])
    arm=None;rows=[]
 assert not rows
def stats(name,side,k,p):
 key=[250007,side,k,p] if name!='step0' else [128,0.8,2,0]
 data=[score(rows,tok=tok) for arm,rows in groups(w/(name+'.log')) if arm==key]
 assert len(data) in [1,2],(name,side,k,p,len(data))
 runs=[];measuring=False
 for line in (w/(name+'.log')).open():
  if line.startswith('ARMGO '):
   measuring=list(map(float,line.split()[1:]))==key
   if measuring:runs.append([])
  elif line.startswith(('RECALL','Q8RECALL','TEACH ','CLOCKS ','VJ_M5N_LANES ')):measuring=False
  elif measuring and line.startswith('STEP '):
   f=line.split()
   if int(f[2])==10:runs[-1].append(float(f[6]))
 assert len(runs)==len(data) and all(runs)
 draft=st.median(st.mean(r) for r in runs)
 return [st.median(x[q] for x in data) for q in ['median','slowest','visible','tokens_per_round']]+[draft]
def bucket(name,side):
 b=[list(map(float,l.split())) for l in (d/(name+'.buckets')).open()]
 return ['/'.join('%.3f'%max(x[j] for x in b if x[:2]==[side,m]) for m in [20,30]) for j in [3,4,5]]
q='638 / .000800 / 30'
i='634 / .001747 / 30'
items=[
 (0,1,2,0,'Original Q8',q+'*','BASE'),
 (1,1,1,0,'FP16 fusion K1',q,'RECHECK'),
 (2,1,2,5,'FP16 fusion and gate',q+'*','KEEP'),
 (3,1,2,5,'Standalone INT8','634 / .001272 / 0','DROP'),
 (4,3,2,5,'Full INT8',i,'KEEP'),
 (5,1,2,5,'Q8 selector',q,'KEEP'),
 (5,3,2,5,'Turbo selector',i,'KEEP'),
 (6,1,2,9,'Q8 adaptive','—','DROP'),
 (6,3,2,9,'Turbo adaptive','—','DROP'),
 (7,1,2,5,'Q8 scores and attention',q,'KEEP'),
 (7,3,2,5,'Turbo scores and attention',i,'KEEP'),
 (8,1,2,10,'Q8 recent words',q+'*','DROP'),
 (8,3,2,10,'Turbo recent words',i+'*','DROP'),
 (9,1,2,15,'Q8 English map',q,'DROP'),
 (9,3,2,15,'Turbo English map',i,'DROP')]
waves=(d/'rails.txt').read_text().splitlines()
print('### Three-card scoreboard')
print()
print('Selected arms of each load. Times in ms, GiB per card and peak junction/HBM in °C. Rates are median / slowest / visible. Top-1 is out of 640 and recall out of 30. An asterisk marks a previous teacher score for an unchanged verifier. Wave 0 also inherits the baseline recall. Wave 6 was a scheduler screen without a new quality run. Wave 1 shows a single K1 run. The separate Pi run follows below.')
print()
print('| Wave | Stage | Dense M20/M30 | AR M20/M30 | MoE M20/M30 | Draft 10 | 256-tok 10-active med/min/visible (250K) | tok/rd | VRAM | Junc/HBM | Top-1 / KL / Recall | KEEP/DROP |')
print('|---|---|---|---|---|---:|---|---:|---:|---|---|---|')
for wave,side,k,p,stage,qual,keep in items:
 name,job,samples,v,j,h,*rest=waves[wave].split()
 g=stats(name,side,k,p)
 cols=[str(wave),stage,*bucket(name,side),'%.3f'%g[4],'/'.join('%.3f'%x for x in g[:3]),'%.3f'%g[3],'%.3f'%float(v),'%.0f/%.0f'%(float(j),float(h)),qual,keep]
 print('| '+' | '.join(cols)+' |')
print()
