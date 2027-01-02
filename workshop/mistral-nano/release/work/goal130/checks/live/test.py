"""Combine W7 histograms and synthetic request timings to exercise the parser on CPU."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import check
w=check.W
from nano import TOKENIZER,Tekken,answer_parts
tok=Tekken(TOKENIZER)
base=[json.loads(line.split(' ',1)[1]) for line in open(w/'sparse7.log') if line.startswith("VJ_M5N_RESULT ")][:10]
lines=[json.dumps({'job':dict(cards=[0,1,2],mask=7,power_cap=175,mclk_mhz=1140)})]
lines+=['private copy lane %s rows 249984'%i for i in range(10)]
for t in range(1,5):
 n=9 if t==4 else 10
 lines.extend([f'BEGIN {n} {t}',f'active decode lanes {n}'])
 if t==4:lines.append('stream prefill start lane 9 rows 32857')
 for i,r in enumerate(base):
  reader=t==4 and i==9
  prompt=32857 if reader else [None,r['prompt_tokens'],250222,250034,r['prompt_tokens']][t]
  d={k:r[k] for k in ('k_hist','accepted','drafted','steps_by_rows','prefill_ms','decode_ms','chunk','lanes')}
  d.update(finish='stop',prompt=prompt,cached=0 if reader else 249984,generated=len(r['ids']),visible=100 if t==3 else len(answer_parts(tok,r['ids'])[1]),id=10*t+i,lane=i,
           sent_ns=t*6000000000+1+i+800000000*reader,done_ns=t*6000000000+5000000000+i)
  lines.append('NANO_METRICS '+json.dumps(d))
  lines.append('CLIENT '+json.dumps(dict(i=10 if reader else i,turn=t,rc=0,chars=100,recall=[True]*3 if t==3 else [])))
 lines.append(f'END {n} {t} wall 10 client_pass {n}')
 if t==4:lines.append('INTERLEAVE True all_wall 30')
lines+=['thermal pause_ms=0.0 peak_j=83.0','cards released in 133 ms: 3 queues, 3718 blocks, 0 errors','Checked 175 W, 1140 MHz, 0 UE, 0 DE']
s=[[1,[28]*3,dict.fromkeys(('0c','45','48'),[83,69]),[1000]*3]]
s.append([31,*s[0][1:]])
raw='\n'.join(lines)
out,errs=check.check(raw,s)
assert not errs,errs
assert not check.check(raw.replace('active decode lanes 10','missing marker'),s)[1]
mutations=[('0 errors','1 errors'),('0 UE','1 UE'),('pause_ms=0','pause_ms=1'),('true, true','true, false'),('INTERLEAVE True','INTERLEAVE False'),('stream prefill start','other'),('"generated": 256','"generated": 64'),('"lane": 0','"lane": 1'),('END 10 1','END 9 1'),('"sent_ns": 6000000001','"sent_ns": 19000000000'),('client_pass 9','client_pass 8'),('"mclk_mhz": 1140','"mclk_mhz": 400')]
for a,b in mutations:
 assert a in raw
 try:err=check.check(raw.replace(a,b,1),s)[1]
 except (ValueError,TypeError):continue
 assert err,(a,b)
for j,m,v in [(88,69,28),(83,71,28),(83,69,30.201)]:
 assert check.check(raw,[[1,[v]*3,dict.fromkeys(('0c','45','48'),[j,m]),[1000]*3],s[1]])[1]
print('PASS CPU parser, W7 shape counters + synthetic sidecar and timing, 15 rejected mutations')
