"""Optimistic service ceilings, not candidate scores. Keep score v2 unchanged."""
from pathlib import Path
import sys,json,copy
src=Path('../../astra2/src');sys.path.insert(0,str(src/'tools'))
import hy41_work_score as v2
data=json.loads((src/'tests/hy41_work_score_cases.json').read_text());print('DERIVED',data['version'],'GU rank 0; excludes one mixed layer')
for gone in (('l1_b','l2_b'),('alu',),('lds',),('alu','lds'),('alu','lds','l1_b','l2_b','ta')):
 credit=0;print('remove',gone)
 for fmt,(card,n,_,candidate) in zip((16,22,22,18,21,23),data['pairs']['gu'],strict=True):
  us,pub,*counters=candidate
  x=dict(counters=dict(zip(data['fields'],counters,strict=True)),publication=pub,times={'stock':us},version=data['version'])
  y=copy.deepcopy(x);y['counters'].update(dict.fromkeys(gone,0));y['times']['stock']=v2.service(y)
  assert y['times']['stock']>0
  a,b=v2.compare([x],[y]);credit+=(a-b)*n
  print(fmt,n,round(v2.service(x),3),round(v2.service(y),3),round((a-b)*n,3))
 print('credit ceiling us',round(credit,3))
