"""One load, two Q8 arms. INT8 compatibility checks use the same host and slots."""
import json,sys,re
from pathlib import Path
w=Path(__file__).resolve().parent
b=w.parent
base="fast"
arms={"fast":("q8",3522,3938),"pathb":("q8",3523,3938),"int8b":("int8",3523,3938)}
depth={1:7,2:3,4:3}
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec):
 transport,low,f=arms[spec]
 line('transport',transport);line('low',low);line("variant",role,spec,16384,f)
def decode(c,k):
 variant('raw','pathb')
 line('decode',k,c,0,256,0)
 order=['fast','pathb']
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
 for spec in ['pathb','int8b']:
  for m in (0,depth[c]):
   variant('facts',spec)
   line('recall',f'facts{stop}',c,m,256,0)
name="jointPathB"+(sys.argv[1] if len(sys.argv)>1 else '')
assert re.fullmatch('jointPathB[a-z0-9]*',name)
line('pairs',1)
line('suite','public')
for stop in (249984,8192,1047552):
 line('load',stop);line('layers',15)
 if stop==249984:
  variant('quality','pathb')
  line('reference',name+'-m1',4,1,160,0)
  for n in range(1,4):line('teacher',name+'-m'+str(n*4),4,n,160,0)
  variant('quality','int8b')
  line('teacher',name+'-i8-m8',4,2,160,0)
  recall(4)
 for m in (1,4,8,12,2,3,5,6,7,9,10,11,13,16,20,24):
  for spec in (('fast','pathb') if (m+int(stop==1047552))%2 else ('pathb','fast')):
   variant("fixed",spec)
   line('verify','fixed',1,m,24,0)
   if m in (1,4,8,12) and spec=='pathb':line("tags","fixed",1,m,12,0)
  if m in (1,4,8,12):
   variant('compat','int8b')
   line('verify','fixed',1,m,24,0)
 if stop==1047552:recall(2)
 for c in {8192:[1,2,4],249984:[4],1047552:[1,2]}[stop]:
  for k in ('prose','code','edit'):decode(c,k)
(b/'bench'/(name+'.plan')).write_text('\n'.join(plan)+'\n')
(w/'wave.json').write_text(json.dumps(dict(name=name,bank="bench-path-b",plan=name+'.plan',base=base,
     specs=['pathb'],width=1,contexts=[8192,1047552],arms=arms),indent=2))
