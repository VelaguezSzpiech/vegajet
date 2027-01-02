import re,sys,csv,collections
from pathlib import Path
data=collections.defaultdict(float); dense={}; gap={};hsa={};base={}
for l in Path(sys.argv[1]).read_text().splitlines():
 if l.startswith('ARM '):
    x=l.split();m=dict(y.split('=') for y in x[2:]);w=int(m['rows']); n=int(m['steps'])
    if x[1]=='base':base[w]=float(m['wall'])
 if l.startswith('path rank ') and ':' in l:
    p=l.split();r=int(p[2][0]);gap[w,r]=float(p[9])/n;hsa[w,r]=float(p[4])/1000/n
 if l.startswith('TAG_MRI '):
    _,w,r,k,ms,b=l.split(); w,r=int(w),int(r);dense[w,r]=int(b)
    data[w,r,k]+=float(ms)
with open('sol.csv','w') as f:
 out=csv.writer(f);out.writerow(['rows','rank','stage_leader','logical_MB','floor_ms','tag_ms','effective_GBs','above_floor_ms','AQL_gap_us_per_step'])
 for w in [8,10,20]:
  for r in range(3):
   d=collections.defaultdict(float)
   for (u,v,k),ms in data.items():
    if (u,v)!=(w,r):continue
    for part in ['gemv_set_fast','idx_score','radix','ar_mix','recur','attn_chunk','down_mix','stage2']:
        if part in k:d[part]+=ms;break
    else:d['rest']+=ms
    out.writerow([w,r,k,'','',ms,'','',''])
   if not d:continue
   for k,b in [('gemv_set_fast',dense[w,r]),('idx_score',8*w*250000*72)]:
    mb=b/1e6;ms=d[k];floor=mb/1167.36
    out.writerow([w,r,k+' group',round(mb,3),round(floor,4),round(ms,4),round(mb/ms,1),round(ms-floor,4),''])
   out.writerow([w,r,'sum','','',sum(d.values()),'','',gap[w,r]])
   print(w,r,*[round(d[k],3) for k in ['gemv_set_fast','idx_score','radix','ar_mix','recur','attn_chunk','down_mix','stage2','rest']],round(sum(d.values()),3),round(hsa[w,r],3),round(gap[w,r],3),dense[w,r])
