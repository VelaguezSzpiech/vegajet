import re,sys,collections,statistics,json
from pathlib import Path
src=Path(sys.argv[1]); vals=collections.defaultdict(dict);d=collections.defaultdict(lambda:collections.defaultdict(float));times=collections.defaultdict(list)
for l in src.read_text().splitlines():
 if l.startswith('ARM '):
    x=l.split(); a=x[1];m=dict(y.split('=') for y in x[2:]);w=int(m['rows']); n=int(m['steps'])
    times[a,w].append(float(m['wall']))
    if a=='base':vals['bytes'][w]=int(m['dense_bytes'])
    if float(m['paused']) or (int(m['diff']) and a not in ['cross','coarse','anchor']):print(l)
 elif l.startswith('path rank 0 '):
    name,count,_,us=l.split()[3:7];name=name.split('/')[0].removeprefix('vj_m5n_')
    d[name][w]+=float(us)/n/1000
 elif l.startswith('VJ_M5N_LANES '):
    r=json.loads(l.split(' ',1)[1]);print([(k,r[k]) for k in ('tokens','tok_s','drafted','accepted','steps_by_rows')])
for key,z in times.items():print(*key,round(statistics.mean(z),4),z)
print(vals)
for k,z in sorted(d.items(),key=lambda kv:-sum(kv[1].values())):print(k,*[round(z[w],4) for w in [8,10,20]])
