"""One resident load with two per-token policies, rebuilt INT8 and a diagnostic anchor pair."""
import json,re,sys
from pathlib import Path
w=Path(__file__).resolve().parent
b=w.parent
base='turbo'
specs=['tail8','tail10']
arms={s:['int8',3523,3938,cap,anchor] for s,cap,anchor in [
 ('turbo',0,0),('tail8',80,0),('tail10',100,0),('anchor8',80,1),('anchor10',100,1)]}
depth={1:7,2:3,4:3}
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec):
 transport,low,f,cap,anchor=arms[spec]
 line('transport',transport);line('mass',cap,anchor);line('low',low);line("variant",role,spec,16384,f)
def decode(c,k):
 i=(('prose','code','edit').index(k)+c+(stop!=8192))%3
 order=[base,*specs]
 order=order[i:]+order[:i]
 groups=[('raw',order[::-1])]
 if c==1:
  groups.extend([('noise0',[base]),('trial',order),('confirm',order[::-1]),('noise1',[base])])
 else:groups.append(('pairtrial',order))
 for role,names in groups:
  for spec in names:
   variant(role,spec)
   line('decode',k,c,0 if role=='raw' else depth[c],256,0)
 if (stop,k,c)==(8192,'code',1):
  line('pairs',0)
  for spec in ('anchor8','anchor10'):
   for m in (0,depth[c]):
    variant('ab',spec)
    line('decode',k,c,m,256,0)
  line('pairs',1)
def recall(c):
 for spec in [base,*specs]:
  for m in (0,depth[c]):
   variant('facts',spec)
   line('recall',f'facts{stop}',c,m,256,0)
name="jointPathC"+(sys.argv[1] if len(sys.argv)>1 else '')
assert re.fullmatch('jointPathC[a-z0-9]*',name)
line('pairs',1)
line('suite','public')
for stop in (249984,8192,1047552):
 line('load',stop);line('layers',15)
 if stop==249984:
  for spec in arms:
   variant('quality',spec)
   if spec in specs:line('reference',name+'-'+spec+'-m1',4,1,160,0)
   line('teacher',name+'-'+spec+'-m8',4,2,160,0)
  recall(4)
 for m in (1,4,8,12,2,3,6,16,20,24):
  for spec in ([base,*specs] if (m+int(stop==1047552))%2 else [*specs[::-1],base]):
   variant("fixed",spec)
   line('verify','fixed',1,m,24,0)
   if m in (1,4,8,12) and spec=='tail10':line("tags","fixed",1,m,12,0)
 if stop==1047552:recall(2)
 for c in {8192:[1,2,4],249984:[4],1047552:[1,2]}[stop]:
  for k in ('prose','code','edit'):decode(c,k)
(b/'bench'/(name+'.plan')).write_text('\n'.join(plan)+'\n')
(w/'wave.json').write_text(json.dumps(dict(name=name,bank="bench-path-c",plan=name+'.plan',base=base,
     specs=specs,width=1,contexts=[8192,1047552],arms=arms),indent=2))
