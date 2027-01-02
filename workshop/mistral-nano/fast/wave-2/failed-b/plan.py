from pathlib import Path
import json
base="fast"
arms={"fast":("q8",3522,3938),"turbo":("int8",3522,3938)}
depth={1:7,2:3,4:3}
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec):
 transport,low,f=arms[spec]
 line('transport',transport);line('low',low);line("variant",role,spec,16384,f)
def decode(c,k):
 variant('raw','turbo')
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
 for m in (0,depth[c]):
  variant('facts','turbo')
  line('recall',f'facts{stop}',c,m,256,0)
line('pairs',1)
line('suite','public')
for stop in (249984,8192,1047552):
 line('load',stop);line('layers',15)
 if stop==249984:
  variant('quality','turbo')
  line('reference','turbo-w2b-m1',4,1,160,0)
  for n in range(1,4):line('teacher','turbo-w2b-m'+str(n*4),4,n,160,0)
  recall(4)
 for m in (1,4,8,12,2,3,5,6,7,9,10,11,13,16,20,24):
  for spec in (('fast','turbo') if (m+int(stop==1047552))%2 else ('turbo','fast')):
   variant("fixed",spec)
   line('verify','fixed',1,m,24,0)
   if m in (1,4,8,12) and spec=='turbo':line("tags","fixed",1,m,12,0)
 if stop==1047552:recall(2)
 for c in {8192:[1,2,4],249984:[4],1047552:[1,2]}[stop]:
  for k in ('prose','code','edit'):decode(c,k)
name="jointWave2b"
Path("bench/jointWave2b.plan").write_text('\n'.join(plan)+'\n')
Path("wave-2/wave.json").write_text(json.dumps(dict(name=name,bank="bench-wave2",plan="jointWave2b.plan",base=base,
     specs=['turbo'],width=1,contexts=[8192,1047552],arms=arms),indent=2))
