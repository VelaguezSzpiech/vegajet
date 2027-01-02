import json,re,os
a={v:json.load(open(f))['kernels'] for v,f in (('sim','sim4.json'),('l1','set-l1.json'),('l1l2','set-l1l2.json')) if os.path.exists(f)}
for k in sorted(a['sim']):
    if 'memcpy' in k or re.search('_k[23]@',k): continue
    if any(k in a[v] for v in a if v!='sim'): print(f'{k:36s}',*[f"{v} {a[v][k]['us']:7.2f}" if k in a[v] else f'{v}    -  ' for v in a])
