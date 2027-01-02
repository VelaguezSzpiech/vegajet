from pathlib import Path
import json
base="copy"
arms={"copy":(256,3938),"solo":(1280,3938),"stack":(1474,3938)}
depth={1:7,2:3,4:3}
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec):
 low,f=arms[spec]
 line('low',low);line("variant",role,spec,16384,f)
def decode(c,k):
 variant('raw','copy')
 line('decode',k,c,0,256,0)
 if c==1:
  order=list(arms)
  a=(('prose','code','edit').index(k)+c+(stop>8192))%len(order)
  order=order[a:]+order[:a]
  lists=[('noise0',[base]),('trial',order),('confirm',order[::-1]),('noise1',[base])]
 else:
  lists=[('pairtrial',['copy','stack']),('pairconfirm',['stack','copy'])]
 for role,names in lists:
  for spec in names:
   variant(role,spec)
   line('decode',k,c,depth[c],256,0)
def recall(c):
 for spec,m in [('copy',0),('stack',depth[c])]:
  variant('facts',spec)
  line('recall',f'facts{stop}',c,m,256,0)
line('pairs',1)
line('suite','public')
for stop in (249984,8192,1047552):
 line('load',stop);line('layers',15)
 if stop==249984:
  variant('quality','stack')
  line('reference','diff-solo-q6',4,1,160,0)
  line('teacher','stack-q6',4,2,160,0)
  recall(4)
 for m in (1,4,8,12,2,3,5,6,7,9,10,11,13,16,20,24):
  for spec in (('copy','stack') if (m+int(stop==1047552))%2 else ('stack','copy')):
   variant("fixed",spec)
   line('verify','fixed',1,m,24,0)
   if m in (1,4,8,12) and spec=='stack':line("tags","fixed",1,m,12,0)
 for spec in ['stack','copy','copy','stack']:
  variant('repeat',spec)
  line('verify','fixed',1,1,64,0)
 if stop==249984:continue
 if stop==1047552:recall(2)
 for c in (1,2,4):
  if stop==1047552 and c==4:line('shared')
  for k in ('prose','code','edit'):decode(c,k)
name="jointQ6"
Path("bench/jointQ6.plan").write_text('\n'.join(plan)+'\n')
Path("wave-d6/wave.json").write_text(json.dumps(dict(name=name,bank="bench-q6",plan="jointQ6.plan",base=base,
     specs=list(arms)[1:],width=1,contexts=[8192,1047552],arms=arms),indent=2))
