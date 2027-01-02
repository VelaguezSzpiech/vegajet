"""Recreate generated files in memory, compare all maps and check installed coverage."""
from pathlib import Path
from unittest.mock import patch
import os,json,hashlib
out=Path(__file__).resolve().parent
W=out.parents[1];os.chdir(W)
os.environ['T']=str(W.parents[1]/'src/tools/m5n')
def compare(path,data,*arg,**kw):
 assert path.is_file() and path.read_text()==data,str(path)
 print('exact',path)
 return len(data)
with patch.object(Path,'write_text',compare):
 for source in ('gen9.py','lex/family.py'):
  file=Path(source).resolve()
  exec(compile(file.read_text(),str(file),'exec'),{'__file__':str(file)})
src=Path('budget.cpp').read_text()
inc=Path('lex/choice.inc').read_text()
def section(raw,start,end):
 i=raw.index(start)
 return raw[i:raw.index(end,i)]
(out/'switch.inc').write_text(section(src,'    std::vector<uint32_t> draft_map;', '    const Mat& screen_head'))
(out/'copy.inc').write_text(section(inc,'        for(unsigned j=0;j<4;++j){', '        L.done("output.weight", src);'))
prefix=Path('../wave/freq64.ids')
d={}
for line in open('sparse7.log'):
 f=line.split()
 if not f:continue
 if f[0]=='ARMGO':key=tuple(map(int,f[1:]));d.setdefault(key,[])
 elif f[0] in ('CLOCKS','RECALL'):key=None
 elif f[0]=='VJ_M5N_RESULT' and key:d[key].append(json.loads(line.split(' ',1)[1]))
def ids(path):
 a=list(map(int,path.read_text().split()))
 assert len(a)==65536 and all(0<=x<y<262144 for x,y in zip(a,a[1:]))
 return set(a)
installed=ids(prefix)
for path in [prefix]+[Path('lex/'+s+'.ids') for s in ('english','mixed','ascii')]:
 p=ids(path); print(path,len(p),'kept',len(p&installed),'removed',len(installed-p))
 for side in (1,3):
  target=[i for r in d[250007,side,2,5][:10] for i in r['ids']]
  assert len(target)==2560
  print('  side',side,'absent',sum(i not in p for i in target),'lost',sum(i in installed and i not in p for i in target))
print('ok')

