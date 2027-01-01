from pathlib import Path
import sys,os,collections as c,re
source=Path('finalresults.py').read_text()
exec(source[source.index('def bucket'):source.index('for l in lines:')])
original=bucket
def bucket(name):
 if 'full_chunk' in name:return 'attention'
 if 'stacked_select' in name or 'packed_score' in name:return 'index'
 if 'latent_i8' in name or 'row_i8' in name:return 'AR+lat'
 return original(name)
b=c.defaultdict(lambda:c.defaultdict(float));label='';steps=None
for l in (Path(os.environ['W'])/sys.argv[1]).read_text().splitlines():
 if l.startswith('CLOCKS '):label=l.split()[-1]
 if l.startswith('ARM profile'):width,steps=map(int,re.findall(r'(?:rows|steps)=(\d+)',l))
 if l.startswith('path rank') and steps:
  m=re.match(r'path rank (\d+)\s+(\S+)\s+(\d+) stages\s+(\d+\.\d+) us ',l)
  if m:b[label,width,int(m[1])][bucket(m[2])]+=float(m[4])*.001/steps
for k,t in b.items():
 print(*k,*[round(x,3) for x in (t['dense'],t['AR+lat'],t['routing']+t['up']+t['down+mix'],t['index'],sum(t.values()))])
