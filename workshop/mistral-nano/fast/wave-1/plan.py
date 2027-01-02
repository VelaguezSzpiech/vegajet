from pathlib import Path
import json
base="copy"
arms={"copy":(256,3938),"fast":(3522,3938)}
depth={1:7,2:3,4:3}
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec):
 low,f=arms[spec]
 line('low',low);line("variant",role,spec,16384,f)
def decode(c,k):
 variant('raw','copy')
 line('decode',k,c,0,256,0)
 order=list(arms)
 if (('prose','code','edit').index(k)+c+(stop!=8192))%2:order=order[::-1]
 if c==1:
  groups=[('noise0',[base]),('trial',order),('confirm',order[::-1]),('noise1',[base])]
 else:
  groups=[('pairtrial',order),('pairconfirm',order[::-1])]
 for role,names in groups:
  for spec in names:
   variant(role,spec)
   line('decode',k,c,depth[c],256,0)
def recall(c):
 for spec,m in [('copy',0),('fast',depth[c])]:
  variant('facts',spec)
  line('recall',f'facts{stop}',c,m,256,0)
line('pairs',1)
line('suite','public')
for stop in (249984,8192,1047552):
 line('load',stop);line('layers',15)
 if stop==249984:
  variant('quality','fast')
  line('reference','diff-scalar-w1',4,1,160,0)
  for n in range(1,4):line('teacher','fast-w1-m'+str(n*4),4,n,160,0)
  recall(4)
 for m in (1,4,8,12,2,3,5,6,7,9,10,11,13,16,20,24):
  for spec in (('copy','fast') if (m+int(stop==1047552))%2 else ('fast','copy')):
   variant("fixed",spec)
   line('verify','fixed',1,m,24,0)
   if m in (1,4,8,12) and spec=='fast':line("tags","fixed",1,m,12,0)
 if stop==1047552:recall(2)
 for c in {8192:[1,2,4],249984:[4],1047552:[1,2]}[stop]:
  for k in ('prose','code','edit'):decode(c,k)
name="jointWave1"
Path("bench/jointWave1.plan").write_text('\n'.join(plan)+'\n')
Path("wave-1/wave.json").write_text(json.dumps(dict(name=name,bank="bench-wave1",plan="jointWave1.plan",base=base,
     specs=['fast'],width=1,contexts=[8192,1047552],arms=arms),indent=2))
