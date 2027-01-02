# q.py KERNEL WHAT|- MOD[:NAME]...   quick dry timing of a launch from the dump
import sys,struct,os
sys.path.insert(0,'/srv/dev/projects/hy41-flash/ffn/work/cold/sim')
import numpy as np, card, isa
mem=[];runs={}
for s in open('/srv/dev-bulk/builds/hy41/ffn/cold/dump.txt'):
    p=s.split()
    if p[1]!='0': continue
    if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
    elif p[3]==sys.argv[1] and sys.argv[2] in ('-',p[4]): runs.setdefault((p[5],p[4]),[0,p])[0]+=1
def owner(v):
    for a,n in mem:
        if a<=v<a+n: return a,n
par={}
for x in os.environ.get('PAR','').split(','):
    if x: a,b=x.split('='); par[a]=float(b)
for (gx,what),(c,p) in runs.items():
    gx,gy,b=int(p[5]),int(p[6]),int(p[7]); ka=bytes.fromhex(p[8])
    own=sorted({owner(v) for v in struct.unpack(f'<{len(ka)//8}Q',ka[:len(ka)//8*8])}-{None})
    segs=[(a,np.zeros((n+4095)&~4095,np.uint8)) for a,n in own]
    if 'split_first' in sys.argv[1]: segs+=[(v,np.zeros(1<<20,np.uint8)) for v in sorted({v&~4095 for v in struct.unpack_from('<2Q',ka,200) if v and not owner(v)})]
    if os.environ.get('FAR'): f0=0x7f0000000000; segs+=[(f0,np.zeros(1<<20,np.uint8))]
    r=[]
    for m in sys.argv[3:]:
        code=isa.Code(m.split(':')[0]); n=m.split(':')[1] if ':' in m else (sys.argv[1] if sys.argv[1] in code.kd else next(iter(code.kd)))
        f=card.launch(code,n,ka,(gx*b,gy,1),(b,1,1),segs,threads=1,par=par); r.append(f"{os.path.basename(m)[:22]} {f['us']:.2f} (start {f.get('start_us',0):.1f} dram {f.get('dram_b',0)/1e6:.1f}MB l2 {f.get('l2_b',0)/1e6:.1f} w/s {f.get('waves_simd')})")
    print(sys.argv[1][7:],what,gx,'x',c,'|',' | '.join(r),flush=True)
