import json,re,ast
from pathlib import Path
w=Path(__file__).absolute().parent
def ras(n):
 rows=(w/n).read_text().splitlines();seen=set()
 for l in rows[1:]:
  bus,name,d=l.split(' ',2);v=ast.literal_eval(d)
  if v.get('ue')!=0 or v.get('de',0)!=0 or (name=='umc_err_count' and 'de' not in v):return False
  seen.add((bus,name))
 return seen=={(b,x+'_err_count')for b in ('0c','45','48') for x in ('gfx','hdp','mmhub','pcie_bif','sdma','umc')}
def check_health(hw,turns):
 text=(w/'live.log').read_text()
 receipt=ast.literal_eval(next(l.split(' ',1)[1]for l in (w/'server.out').open()if l.startswith('GRANT ')))
 pauses=list(map(float,re.findall(r'^thermal pause_ms=([0-9.]+)',text,re.M)))
 num=sum(bool(t['responses'])for t in turns)
 queue=json.loads((w/'post.queue').read_text())
 hw.update(pauses=len(pauses),queue_clear=queue.get('mode')=='managed' and not queue.get('jobs') and queue.get('queue_clear_cards')==[0,1,2],receipt=receipt)
 pre,post=[float((w/n).read_text().splitlines()[0])for n in ('pre.ras','post.ras')]
 samples=[json.loads(l)for l in (w/'health.jsonl').open()]
 VR=[tuple(map(float,l.split()))for l in (w/'health.jsonl.vr').read_text().splitlines()]
 # Every sample has a matched measurement within the monitor polling interval.
 clocks=bool(len(VR)==len(samples) and pre<=VR[0][0]<=samples[0][0]<samples[-1][0]<=post and
             all(0<v<122 and 0<=s[0]-stamp<=2 for (stamp,v),s in zip(VR,samples)) and
             all(0<y[0]-x[0]<=4 for x,y in zip(samples,samples[1:])))
 hw['ok']=(hw['ok'] and clocks and 0<hw['vr']<122 and hw['queue_clear'] and receipt['cards']==[0,1,2] and receipt['power_cap']==175 and receipt['mclk_mhz']==1140
     and len(pauses)==num and all(x==0 for x in pauses) and all(t['vr']<122 and t['cool'][1]<=(116 if t['op']in ('answer','recall') or not t['k'] else 118) for t in turns)
     and len(hw['release'])==1 and int(hw['release'][0][2])>0 and hw['samples']>=int(hw['elapsed']/2) and 'S4_COMPLETE 3 43' in text)
