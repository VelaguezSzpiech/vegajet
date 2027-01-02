import collections, math, re, subprocess, json
from pathlib import Path
trace='clmega/work/traces/mega12-trace-p1200.tsv'
moddir=Path('clmega/work/mod/m10')
# parse m1 arm0 blocks (width 1), each step block has P rows for 3 ranks
blocks=collections.defaultdict(lambda: collections.defaultdict(list))
cur=None
for l in open(trace):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M':
        cur=(int(t[1]),int(t[2])); continue
    if t[0]!='P' or cur is None or cur[1]!=1 or len(t)<18 or t[4]=='BARRIER': continue
    step,width=cur; rank=int(t[2]);
    name=t[4].replace('@vram','')
    gx,gy,gz,wx,wy,wz=int(t[5]),int(t[6]),int(t[12]),int(t[7]),int(t[13]),int(t[14])
    groups=math.ceil(gx/wx)*math.ceil(gy/wy)*math.ceil(gz/wz)
    enq=int(t[9]); s=int(t[10]); e=int(t[11]); dur=(e-s)/25.0
    idx=int(t[3])
    blocks[step][rank].append((s,e,idx,name,groups,gx,gy,gz,wx,wy,wz,dur))
# only step0 counts? check const across steps
for step in sorted(blocks):
    c=collections.Counter()
    for r,arr in blocks[step].items():
        for x in arr:
            if x[4]<=8: c[x[3]]+=1
    print('step',step,'total low launches',sum(c.values()),'names',len(c),file=__import__('sys').stderr)
# average count per step across 8 steps (include multiplied counts per rank)
step_counts={}
for name in ['']:
    pass
cnt=collections.Counter(); groups_by=collections.defaultdict(set)
for step in blocks:
    for r,arr in blocks[step].items():
        for x in arr:
            if x[4]<=8:
                cnt[x[3]]+=1; groups_by[x[3]].add(x[4])
steps_n=len(blocks)
print('total low launches per step avg',sum(cnt.values())/steps_n)
# code sizes across modules
sizes={}; files={}
for f in sorted(moddir.glob('*.hsaco')):
    out=subprocess.run(['/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf','-sW',str(f)],capture_output=True,text=True).stdout
    for line in out.splitlines():
        m=re.match(r'\s*\d+:\s+[0-9a-f]+\s+(\d+)\s+FUNC\s+\S+\s+\S+\s+\d+\s+(\S+)$',line)
        if m:
            sz=int(m[1]); nm=m[2]
            if nm not in sizes or sz>sizes[nm]: sizes[nm]=sz; files[nm]=f.name
# intervening kernels per card between repeats: use step0 rank sequences sorted by time
inter=collections.defaultdict(collections.Counter); interbytes=collections.defaultdict(list); interdetail={}
for r,arr in blocks[0].items():
    arr.sort()
    last={}
    for x in arr:
        s,e,idx,name,groups,*rest, dur=x
        if name in last:
            prev_i=last[name]
            mid=[arr[j][3] for j in range(prev_i+1, arr.index(x))] if False else []
        last[name]=idx
# simpler enumerate positions
for r,arr in blocks[0].items():
    arr.sort()
    lastpos={}
    for pos,x in enumerate(arr):
        name=x[3]
        if name in lastpos and x[4]<=8:
            p=lastpos[name]
            mids=[arr[j][3] for j in range(p+1,pos)]
            # count distinct and first few
            seq=tuple(dict.fromkeys(mids))
            inter[name][seq]+=1
            b=sum(sizes.get(n,0) for n in mids)
            interbytes[name].append((len(mids),b))
        lastpos[name]=pos
rows=[]
for name,c in cnt.items():
    n=c/steps_n
    gs=sorted(groups_by[name])
    sz=sizes.get(name)
    # median between count/bytes
    ib=interbytes.get(name,[])
    med_n=collections.median if hasattr(collections,'median') else None
    import statistics
    mn=statistics.median([a for a,b in ib]) if ib else None
    mb=statistics.median([b for a,b in ib]) if ib else None
    # most common exact distinct intervening sequence
    top=inter[name].most_common(1)[0] if inter[name] else ((),0)
    rows.append((name,n,gs,sz,mn,mb,len(top[0]),top[1]))
rows.sort(key=lambda x:(-(x[1]*(x[3] or 0))))
print(f"{'kernel':34s} {'cnt/step':>8s} {'groups':>10s} {'codeB':>7s} {'between_n':>9s} {'between_B':>9s} {'distinct':>8s} {'cases':>5s}")
for r in rows:
    print(f"{r[0]:34s} {r[1]:8.2f} {str(r[2]):>10s} {str(r[3]):>7s} {str(r[4]):>9s} {str(r[5]):>9s} {r[6]:8d} {r[7]:5d}")
# print example intervening sequences for top rows
for r in rows[:20]:
    name=r[0]; seq,n=inter[name].most_common(1)[0]
    print('SEQ',name,n,'->',','.join(seq[:12]),flush=True)
