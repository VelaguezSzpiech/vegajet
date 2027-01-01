from pathlib import Path
import json
base="copy"
arms={"copy":(256,3938),"merge":(450,3938),"burst":(962,3938)}
depth={1:7,2:3,4:3}
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec):
 low,f=arms[spec]
 line('low',low);line("variant",role,spec,16384,f)
def decode(c,k):
 variant('raw','copy')
 line('decode',k,c,0,256,0)
 order=list(arms) if c==1 else ['copy','burst']
 a=(('prose','code','edit').index(k)+c+(stop>8192))%len(order)
 order=order[a:]+order[:a]
 lists=[('trial',order),('confirm',order[::-1])]
 if c==1:lists=[('noise0',[base])]+lists+[('noise1',[base])]
 for role,names in lists:
  for spec in names:
   variant((role if c==1 else ('pair'+role)),spec)
   line('decode',k,c,depth[c],256,0)
def recall(c):
 for spec,m in [('copy',0),('burst',depth[c])]:
  variant('facts',spec)
  line('recall',f'facts{stop}',c,m,256,0)
line('pairs',1)
line('suite','public')
for stop in (249984,8192,1047552):
 line('load',stop);line('layers',15)
 if stop==249984:
  variant('quality','burst')
  line('teacher','burst-d5',4,2,160,0)
  recall(4)
 for m in (1,4,8,12,2,3,5,6,7,9,10,11,13,16,20,24):
  for spec in (('copy','burst') if (m+int(stop==1047552))%2 else ('burst','copy')):
   variant("fixed",spec)
   line('verify','fixed',1,m,24,0)
   if m in (1,4,8,12) and spec=='burst':line("tags","fixed",1,m,12,0)
 if stop==249984:continue
 if stop==1047552:
  recall(2)
  variant('oracle','copy')
  line('recall',f'facts{stop}',2,0,256,1)
  line('recall','private4',1,0,256,0)
  line('recall','private4',1,0,256,1)
  line('recall','private43',2,0,256,0)
 for c in (1,2,4):
  if stop==1047552 and c==4:
   line('shared');recall(4)
   variant('oracle','copy')
   line('recall',f'facts{stop}',4,0,256,1)
   line('recall','rotate4321',4,0,256,0)
  for k in ('prose','code','edit'):decode(c,k)
name="jointD5"
Path("bench/jointD5.plan").write_text('\n'.join(plan)+'\n')
Path("wave-d5/wave.json").write_text(json.dumps(dict(name=name,bank="bench-d5",plan="jointD5.plan",base=base,
     specs=list(arms)[1:],width=1,contexts=[8192,1047552],arms=arms),indent=2))
print(len(plan),'plan operations')
