from pathlib import Path
import json,sys,statistics,re,collections
f=Path(sys.argv[1])
s=f.read_text()
b=collections.defaultdict(float)
for line in s.splitlines():
    if line.startswith('BUCKET '):print(line)
    if line.startswith('path rank 0 '):
        name,count,_,us=line.split()[3:7]
        group='other'
        if 'idx_' in name or '_fmv/' in name or 'gemv_q8_fused' in name:group='index'
        if 'idx_score' in name:group='score'
        if 'idx_select' in name or 'radix_' in name:group='select'
        if 'attn_' in name:group='attention'
        if 'ar_mix' in name:group='AR+mix'
        if 'stage1' in name or 'recur' in name or 'router' in name:group='GDP+router'
        if 'stage2' in name or 'down_mix' in name or 'up_lat' in name:group='MoE+mix'
        b[group]+=float(us)/24000
print('buckets',[(k,round(v,3)) for k,v in b.items()])
data={};d=0
for l in s.splitlines():
    if l.startswith('row probe depth '):d=int(l.split()[-1])
    if l.startswith('VJ_M5N_RESULT '):
        r=json.loads(l.split(' ',1)[1])
        data.setdefault(d,{})[int(r['id'])]=r['ids']
    if l.startswith('VJ_M5N_LANES '):
        x=json.loads(l.split(' ',1)[1])
        print('mode',d,'rate',x['tok_s'],'drafted/accepted',x['drafted'],x['accepted'],'ms',x['decode_ms'],'rows',max(i+1 for i,n in enumerate(x['steps_by_rows']) if n))
if 0 in data:
 for k,r in data.items():print(k,'match',sum(a==b for i in r for a,b in zip(r[i],data[0][i])),'/',sum(map(len,r.values())))
print('peak',max(max(r[1]) for r in map(json.loads,f.with_suffix('.jsonl').read_text().splitlines())))
