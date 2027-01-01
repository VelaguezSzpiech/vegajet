"""One fixed trajectory, wall and tagged critical-path attribution in ms/step."""
from pathlib import Path
import collections as cc, json,statistics,re,sys,csv
w=Path(__file__).absolute().parent
path=cc.defaultdict(lambda:cc.defaultdict(float));wall={};tag={};details=[]
op=None
for l in open(w/'live.log'):
 if l.startswith('S4_ARM '):
  _,idx,trial,a,op,label,prefix,c,m,n,scale=l.split()
  m=int(m)
 elif l.startswith('S4_STEP '):
  _,width,count,stamp,ms,byte=l.split()
  assert width==str(m) and count==n
  (tag if int(stamp) else wall)[a,m]=float(ms)
 elif op=='tags' and l.startswith('path rank '):
  b=l.split()
  if len(b)<8 or b[5]!='stages':continue
  name=b[3].split('/',1)[0].removeprefix('vj_m5n_')
  micros=float(b[6])/int(n)
  details.append((a,m,int(b[2]),b[3],int(b[4])/int(n),micros))
  path[a,m,int(b[2])][name]+=micros/1000
assert len(path)==45 and len(wall)==len(tag)==15
with (w/'MRI.csv').open('w') as f:
 out=csv.writer(f);out.writerow(('arm','M','rank','kernel/grid','launches_per_step','us_per_step'));out.writerows(details)
mx={k:max(range(3),key=lambda j:sum(path[k[0],k[1],j].values())) for k in wall}
print('wall',wall)
print('critical',[(a,m,mx[a,m],round(sum(path[a,m,mx[a,m]].values()),2),round(tag[a,m],2))for a,m in wall])
def critical(a,m):
 return path[a,m,mx[a,m]]
text=['# Ten-slot replay at 249,984 cached positions','',
'MEASURED in a single process using identical teacher tokens. Untagged fixed steps use 18 iterations. The per-kernel rows use a separate 12-step capture and report the longest ranked device path including waits and timestamp overhead. MRI.csv contains all three ranks and grid widths. One device may wait for a slower peer.','',
'Profile | M | Wall ms | Tagged ms | Longest rank | Sum of path ms','---|---:|---:|---:|---:|---:']
for a,m in wall:text.append(f'{a} | {m} | {wall[a,m]:.4f} | {tag[a,m]:.4f} | {mx[a,m]} | {sum(critical(a,m).values()):.4f}')
for a,b in [('base','q8'),('turbo0','turbo'),('turbo','max')]:
 text.extend(['',f'## {a} → {b} in ms per step','',
              'Kernel | M10 old → new | M20 old → new | M30 old → new','---|---:|---:|---:'])
 keys=set().union(*(critical(k,m).keys() for k in [a,b] for m in [10,20,30]))
 for kernel in sorted(keys,key=lambda x:-max(critical(k,m).get(x,0)for m in [10,20,30]for k in (a,b))):
  text.append(kernel+' | '+' | '.join(f'{critical(a,m).get(kernel,0):.4f} → {critical(b,m).get(kernel,0):.4f}'for m in [10,20,30]))
for a in ['base','q8','turbo0','turbo','max']:
 (w/f'{a}-mri.json').write_text(json.dumps({f'M{m}/{k}':v for m in (10,20,30)for k,v in critical(a,m).items()},indent=2))
(w/'MRI.md').write_text('\n'.join(text)+'\n')
