"""Rescore all long engine waves using exactly the shipping Python metrics."""
import sys, json, os, statistics as st
from pathlib import Path
w=Path(os.environ['W'])
sys.path.insert(0,os.environ['T'])
from nano import message,Tekken,TOKENIZER
from swarm_score import visible,score
tok=Tekken(TOKENIZER)
for name in ['q8','repeat','turbo','whole','idxwave','merit','sparse7','lex8','map9']:
 rows=[];cohorts=0; mismatches=0; arm=False
 for line in (w/(name+'.log')).open():
  if line.startswith('ARMGO '):
   arm=int(line.split()[1])>=250000
   assert not rows
  if line.startswith('VJ_M5N_RESULT ') and arm:
   r=json.loads(line.split(' ',1)[1]);rows.append(r)
   v=visible(r['ids'],tok)
   if v!=len(tok.encode(message(tok,r['ids'])['content'])):mismatches+=1
   if len(rows)==10:
    answer=score(rows,tok=tok)
    assert min(r['cached_tokens'] for r in rows)==249984
    cohorts+=1;rows=[]; arm=False
 print(name,cohorts,'cohorts',cohorts*2560,'tokens, visible BPE reconstruction differs',mismatches, flush=True)
