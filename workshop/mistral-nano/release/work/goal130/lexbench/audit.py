"""Offline checks for Card 0 correctness, safety guard and index coverage. No device I/O."""
import json,re,math,sys,types,runpy
from pathlib import Path
assert __debug__
monitor=types.SimpleNamespace()
sys.modules['monitor']=monitor
guard=runpy.run_path('watch.py')
def reject(f,*args):
 try:f(*args)
 except RuntimeError:return
 raise AssertionError('unsafe condition accepted')
job={'cards':[0],'power_cap':175,'mclk_mhz':1140}
guard['verify_lease'](job)
for changes in ({'cards':[0,1]},{'cards':[1]},{'power_cap':176},{'power_cap':174},{'mclk_mhz':1000}):
 reject(guard['verify_lease'],job|changes)
peak=[0.,0.,0.]
for j,m,v,ok in [(83.,69.,30.19,True),(88.,64.,.3,False),(78.,71.,.3,False),(80.,67.,30.21,False),(0.,60.,.5,False),(75.,0.,.5,False),(67.,56.,-.01,False)]:
 monitor.telemetry=lambda watts:{'0c':(j,m)}
 monitor.read=lambda path:str(round(v*2**30))
 if ok:guard['sample'](peak)
 else:reject(guard['sample'],peak)
assert peak[:2]==[83,69]
print('PASS mock lease, junction, HBM and VRAM guard failures')
wide=recent=groups=empty=single=words=0
for n in [8,9,10]:
 for rows in [1,257,21824,21856,24576,24577,32768,54624,87360,87391,87392]:
  seen=[0]*rows
  for x in range(96):
   for lane in range(64):
    for k in range(4):
     for i in range(x*256+lane+64*k,rows,24576):
      assert i//256%96==x;seen[i]+=1
  assert min(seen)==max(seen)==1
  wide+=3
 for lo,hi in [(0,21824),(21824,87392),(21856,87360),(32768,54624),(54624,87392)]:
  assert lo+640<=hi<=87392
  for v in range(4):
   lanes=[(3+7*t+v)%10 for t in range(n)]
   assert len(set(lanes))==n
   recent+=1
   for t,lane in enumerate(lanes):
    valid=set()
    for block in range(8):
     count=[8,(block+t)%9,0,0][v]
     empty+=count==0;single+=count==1;groups+=1
     for w in range(8-count,8):
      p=(block*8+w)*10+(lane+10-lanes[0])%10
      j=hi-1-p if p<320 else lo+(639-p)
      assert (lo<=j<lo+320 or hi-320<=j<hi) and j not in valid
      valid.add(j);words+=1
assert (wide,recent,empty,single)==(99,60,2280,120)
print('PASS coverage',wide,'wide',recent,'recent',groups,'candidate groups',words,'valid scattered scores')
text=Path('card.log').read_text()
obj=json.JSONDecoder().raw_decode(text)[0]['job']
guard['verify_lease'](obj)
assert 'cards released in ' in text and '1 queues, 13 blocks, 0 errors' in text
assert 'heat pause_ms=0.0' in text
assert 'card0 PASS wide=99 recent=60 empty_groups=2280 single_groups=120 cpu_scores=17280 direct_comparisons=86400' in text
j,m,v=json.loads(re.search('UE=0 DE=0 peak j/hbm/GiB (.*)',text)[1])
assert 0<j<88 and 0<m<71 and 0<v<=30.2
assert all(f'card0 PASS {s} n={n} 'in text for n in [8,9,10] for s in ['wide','recent'])
assert Path('cpu.log').read_bytes()==Path('safe2.log').read_bytes()
assert Path('bench').read_bytes()==Path('bench.rebuild').read_bytes()
print('PASS owner hardware log, ASan/UBSan CPU output, reproduced Card 0 binary')
