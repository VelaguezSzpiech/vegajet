import collections, math, os, re, struct, sys, statistics, subprocess
from pathlib import Path
sys.path.insert(0, '/srv/dev/projects/ds41-iq1m/dsmoe/work/simlocal')
import card, isa
os.environ.setdefault('SIM_NOPAUSE','1')
trace=sys.argv[1]; moddir=Path(sys.argv[2]); width=int(sys.argv[3])
# parse blocks of this width
seen=collections.defaultdict(lambda:[0,None,None])  # key -> count launches, sample (ka,gx,gy,gz,wx,wy,wz,seg), groups
nsteps=0; cur=None; steps=set()
for l in open(trace):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M':
        cur=(int(t[1]),int(t[2]))
        if cur[1]==width and t[3]=='begin': steps.add(cur[0])
        continue
    if t[0]!='P' or cur is None or cur[1]!=width or len(t)<18 or t[4]=='BARRIER': continue
    ka=bytes.fromhex(t[17]); gx,gy,gz,wx,wy,wz=int(t[5]),int(t[6]),int(t[12]),int(t[7]),int(t[13]),int(t[14])
    groups=math.ceil(gx/wx)*math.ceil(gy/wy)*math.ceil(gz/wz)
    if groups>8 or groups!=1: continue
    name=t[4].split('@')[0]
    key=(name,gx,gy,gz,wx,wy,wz,int(t[15]))
    seen[key][0]+=1
    if seen[key][1] is None: seen[key][1]=(ka,(gx,max(1,gy),max(1,gz)),(wx,max(1,wy),max(1,wz)),int(t[15]))
    seen[key][2]=groups
nsteps=len(steps) or 8
needed={k[0] for k in seen}
# map kernel to hsaco by readelf
filemap={}
for f in sorted(moddir.glob('*.hsaco')):
    out=subprocess.run(['/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf','-sW',str(f)],capture_output=True,text=True).stdout
    for line in out.splitlines():
        m=re.match(r'\s*\d+:\s+[0-9a-f]+\s+\d+\s+FUNC\s+\S+\s+\S+\s+\d+\s+(\S+)$',line)
        if m and m[1] in needed: filemap[m[1]]=f
loaded={}
for nm,f in filemap.items():
    if f not in loaded:
        code=isa.Code(str(f)); card.compile_code(code); loaded[f]=code
namecode={nm:loaded[f] for nm,f in filemap.items()}
print('width',width,'steps',nsteps,'unique low keys',len(seen),'needed',len(needed),'mapped',len(namecode),file=sys.stderr)
rows={}
for key,(cnt,sample,groups) in seen.items():
    name=key[0]
    if name not in namecode:
        print('MISSING',name,file=sys.stderr); continue
    ka,grid,block,seg=sample
    cnt_step=cnt/nsteps
    if name not in rows: rows[name]=dict(cnt=0,diff=0.,u0=0.,groups=groups,err=0)
    rows[name]['cnt']+=cnt_step
    segs=[]
    if name=='vj_ds41_iq1m_p2p_wait_m6':
        import numpy as np
        f0,f1,f2,st,ep,nf=struct.unpack('<QQQQII',ka[:40])
        pages={}
        for fl in (f0,f1,f2)[:max(0,min(3,nf))]:
            if not fl: continue
            b=fl&~4095; pages.setdefault(b,np.zeros(4096,dtype=np.uint8)); off=fl-b
            pages[b][off:off+4]=np.frombuffer(struct.pack('<I',ep),dtype=np.uint8)
        if st: pages.setdefault(st&~4095,np.zeros(4096,dtype=np.uint8))
        segs=list(pages.items())
    try:
        r0=card.launch(namecode[name],name,ka,grid,block,segs,par={'fetch':100},lds_extra=seg,threads=2,dry=True)
        r1=card.launch(namecode[name],name,ka,grid,block,segs,par={'fetch':545},lds_extra=seg,threads=2,dry=True)
        diff=r1['us']-r0['us']; us0=r0['us']
        rows[name]['diff']+=cnt_step*diff; rows[name]['u0']+=cnt_step*us0
        if 'error' in r0 or 'error' in r1: rows[name]['err']+=cnt_step
    except Exception as e:
        rows[name]['err']+=cnt_step
        print('ERR',name,str(e)[:100],file=sys.stderr)
print(f"{'kernel':36s} {'cnt/step':>8s} {'grp':>4s} {'fetch0_us':>9s} {'d245_us':>9s} {'loss/step':>9s}")
for n,r in sorted(rows.items(), key=lambda kv:-kv[1]['diff']):
    print(f"{n:36s} {r['cnt']:8.2f} {r['groups']:4d} {r['u0']:9.2f} {r['diff']:9.2f} {r['diff']:9.2f}")
print('TOTAL low-group fetch diff per step (all cards, us):',sum(r['diff'] for r in rows.values()))
