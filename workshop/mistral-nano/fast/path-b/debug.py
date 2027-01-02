from pathlib import Path
import collections
base=Path(__file__).resolve().parents[1]
for m in [4]:
 counts=collections.Counter(); by=collections.Counter()
 wanted=False; variant=''
 for idx,l in enumerate((base/'jointWave1.log').read_text().splitlines()):
    if l.startswith('FAST_VARIANT '):variant=l.split()[1:3]
    if l.startswith('FAST_ARM '):
        t=l.split()
        wanted=(t[1]=='verify' and t[3]=='8192' and int(t[5])==m and variant==['fixed','fast'])
    if 11493<idx<11500:print(idx,l[:74],wanted,variant)
    if not wanted: continue
    if not l.startswith('TAG_MRI '):continue
    _,width,rank,op,ms,n,r,ws=l.split()
    if rank!='0': continue
    k=op.split('/')[1].split('#')[0]
    if k not in ('tile2d','solo4','solo8','solo_down','once_strip4','collapse'): continue
    key=(k,ws,int(n))
    by[key]+=float(ms)
    counts[key]+=1
 for k,total in by.most_common(16):print(m,*k,counts[k],round(total,4))
