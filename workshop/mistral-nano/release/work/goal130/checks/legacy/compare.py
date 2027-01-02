from repro import *
import re
F=Path(os.environ['F']);W=Path(os.environ['W'])
def symbols(f):
 code=f.read_bytes()
 sections=subprocess.check_output(['readelf','-WS',f],text=True)
 line=next(l for l in sections.splitlines() if ' .text ' in l)
 s=line.split('.text')[1].split()
 vaddr,off,size=map(lambda h:int(h,16),s[1:4])
 defs=subprocess.check_output(['readelf','--dyn-syms','-W',f],text=True)
 ret={}
 for l in defs.splitlines():
  if ' FUNC ' in l:
   _,val,n,_,_,_,_,k=l.split();a=int(val,16)-vaddr+off;ret[k]=code[a:a+int(n)]
 return ret
profiles={}
for file in [W/'q8.log',W/'step0.log',W/'repeat.log',W/'turbo.log']:
 for l in file.read_text().splitlines():
  if l.startswith('profile rank '):
   fields=l.split();k=fields[3].split('/')[0]
   profiles[k]=profiles.get(k,0)+int(fields[4])
host=(S/'tools/m5n/vj_m5n_engine.cpp').read_text()
names=[l.split(':')[0] for l in Path('../compare.log').read_text().splitlines() if l.startswith('long')]
for n in names:
 a=symbols(N/n);b=symbols(F/n)
 for k in sorted(a.keys()|b.keys()):
  old=a.get(k,b'');new=b.get(k,b'')
  if old==new:continue
  match=next((l.strip() for l in host.splitlines() if '"'+k+'"' in l),'unresolved')
  print(n[14:-3],k,len(old),len(new),profiles.get(k,0),match[:144],sep='\t')
