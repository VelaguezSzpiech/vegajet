from pathlib import Path
import re
r=Path('joint/pmc/results')
def values(log,patt):
 v=re.search(patt,(r/(log+'.log')).read_text(),re.M)
 assert v,log
 return [float(s) for s in v.groups()]
def saving(log,patt,n):
 a,b=values(log,patt)
 print("MEASURED",log,"%.4f -> %.4f us"%(a,b),"times",n)
 return (a-b)*n
total=saving('chunk1',r'^PASS nh=6 M=8 trial=1 .*?base_us=([.\d]+) trial_us=([.\d]+)',8)
total+=saving('open1',r'^M=8 .*?median us ([.\d]+) -> ([.\d]+)',20)
total+=saving('stage1',r'^M8 .*?medians_us A=([.\d]+) B=([.\d]+)',32)
total+=saving('recurr64',r'^EXACT .*?M=8 .*?base=([.\d]+) test=([.\d]+)',32)
total+=saving('latf32',r'^M8 .*?stock=([.\d]+) latent=([.\d]+)',28)
print("DERIVED rank-0 isolated M8 per-step aggregate excluding routing",total/1000)
route=float([s for s in Path('joint/screen.tsv').read_text().splitlines() if s.startswith('8 ')][0].split()[3])
print('MEASURED M8 route paired us',route,'times',28)
print("DERIVED rank-0 isolated M8 step sum", (total+route*28)/1000, "ms. Ignores overlap and actual peer latency. No achieved speed claim.")
assert total+route*28>=1500
