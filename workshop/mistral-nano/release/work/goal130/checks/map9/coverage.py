from pathlib import Path
import os,json,sys
w=Path(__file__).resolve().parents[2];os.chdir(w)
sys.path.insert(0,str(w.parents[1]/'src/tools/m5n'))
from nano import Tekken,TOKENIZER
tok=Tekken(TOKENIZER);d=tok.by_id
maps={name:set(map(int,path.read_text().split())) for name,path in [('freq64',Path('../wave/freq64.ids'))]+[(n,Path(f'lex/{n}.ids')) for n in ('english','mixed','ascii')]}
for name,m in maps.items():
 b=maps['freq64'];lost=b-m
 non_ascii=lambda s:sum(not d.get(i,b'').isascii() for i in s)
 print(name,'non_ascii',non_ascii(m),'ascii_or_special',len(m)-non_ascii(m),'lost_non_ascii',non_ascii(lost),'lost_ascii_or_special',len(lost)-non_ascii(lost))
from collections import defaultdict
groups=defaultdict(list);key=None
for line in open('sparse7.log'):
 f=line.split()
 if not f:continue
 if f[0]=='ARMGO':
  key=tuple(map(int,f[1:]));key=('speed',key[0],key[1]) if key[-2:]==(2,5) and key[1] in (1,3) else None
 if f[0]=='RECALL':key=('recall',250007,int(f[1]))
 if f[0] in ('CLOCKS','TEACH'):key=None
 if key is not None and f[0]=='VJ_M5N_RESULT':
  r=json.loads(line.split(' ',1)[1]);groups[key].append(r['ids'])
for k,vs in groups.items():
 y=[i for v in vs[:10] for i in v]
 print(k,len(y),'missing',[(name,sum(i not in m for i in y)) for name,m in maps.items()])

