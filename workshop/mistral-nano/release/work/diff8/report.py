import re,sys,collections
b={}
for line in open(sys.argv[1]):
 if line.startswith("BUCKET "):
    _,n,mode,_,ms=line.split()
    if mode=='profile=0': b[n]=collections.defaultdict(float,wall=float(ms))
    continue
 if line.startswith('path rank 0 '):
    name,count,_,us=line.split()[3:7]
    group='other'
    if 'idx_' in name or '_fmv/' in name or 'gemv_q8_fused' in name:group='index'
    if 'attn_' in name:group='attention'
    if 'ar_mix' in name:group='AR+mix'
    if 'stage1' in name:group='GDP+router' if int(count)>192 else 'attention+router'
    if 'stage2' in name:group='stage2+MoE'
    if 'down_mix' in name or 'up_lat' in name:group='MoE+mix'
    b[n][group]+=float(us)/24000
print(b)
for k in b['8192']:
 print(k,*[round(x,3) for x in (b['8192'][k],b['250007'][k],b['250007'][k]-b['8192'][k])])
