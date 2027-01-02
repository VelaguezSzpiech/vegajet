"""pair.py DUMP MODS LAYERS SEEDS [CARDS]   vj_hy41_site_en_mix / _engram against their _t forms on launches of the real list: every byte of every buffer equal (k.sync has the same layout), us old -> new.
Per seed: 0 plain, 1 small values, 2 large values, 3 an earlier failure, LOST=DIR: copies of both modules with a wait limit of 0 ticks and missing cells / lines: both must set the status word."""
import sys; import real; from real import *
lost=os.environ.get('LOST'); mods=sys.argv[2].split(',')
if lost:
    o=[]
    for f in mods:
        if os.path.isdir(f): o.append(f); continue
        b=open(f,'rb').read(); p=lambda v:struct.pack('<I',v); assert b.count(p(5000001))==2 and b.count(p(5000000))==1,f; g=os.path.join(lost,os.path.basename(f)); b=b.replace(p(5000001),p(1)); open(g,'wb').write(b.replace(p(5000000),p(0 if os.environ.get('ALL') else 1000)))   # 5000001: product cells, peers' lines, a few looks instead of 0.2 s; 5000000: sums of the groups
        o.append(g)
    mods=o
fn=load(mods); print('simulator',card.version(),flush=True); bad=n=0; us={}
from hy41_site_sim import lines
def prepare(m,L,seed):
    q=L['vj_hy41_site_engram'][7]; mk=L['vj_hy41_site_en_mix'][7]; tx=struct.unpack_from('<7Q2I',q); me,tag=tx[7],tx[8]; g=np.random.default_rng(1000+seed); size=(1,1e-3,30,1)[seed%4]
    m.view(tx[6],4)[:]=int(seed%4==3 and not lost); P,S=struct.unpack_from('<2Q',q,64); post,=struct.unpack_from('<Q',q,88); pg=(g.standard_normal((3,3072))*size).astype('<f4')
    m.view(P,12288,np.float32)[:]=pg[me]; m.view(S,49152,np.float32)[:]=g.standard_normal(12288)*3*size; m.view(post,16,np.float32)[:]=g.random(4)*1.5+.2
    for p in range(3):
        if p!=me:
            b=lines(pg[p],tag)
            if lost=='' or not lost or seed%2: pass
            else: b=b.copy(); b.reshape(-1)[g.integers(b.size)]^=4
            if lost and seed==5: b=np.zeros_like(b)
            m.view(tx[3+p]+16384,b.nbytes)[:]=b.reshape(-1)
    bx=struct.unpack_from('<3Q',mk); tg,=struct.unpack_from('<I',mk,80); v=(g.standard_normal((3,5120))*size).astype('<f4').view(np.uint32); w=np.stack([v[0],v[1],v[2],chk(v[0],v[1],v[2],tg)],1)
    if lost and seed%2: w[:1024*1,3]^=1<<16           # the first plane carries the tag before
    for z in bx: m.view(z,w.nbytes,np.uint8)[:]=w.reshape(-1).view(np.uint8)
    return tx[6]
def run(m,f,x,name=None):
    # The simulator's clock stands still in an idle loop: a limit cannot run out there, it reports a deadlock instead. Then the status word as it stands at that moment counts.
    try: return m.launch(f,x,None,name)
    except NotImplementedError as e:
        if not lost or 'deadlock' not in str(e): raise
        return {'us':float('nan')}
for l in map(int,sys.argv[3].split(',')):
    for c in map(int,(sys.argv[5] if len(sys.argv)>5 else '0,1,2').split(',')):
        for seed in range(int(sys.argv[4])):
            m=Mem(sys.argv[1],seed); L={x[2].removesuffix('_t'):x[:2]+(x[2].removesuffix('_t'),)+x[3:] for x in m.runs if x[0]==c and x[1]==l and x[2].startswith(('vj_hy41_site_en_mix','vj_hy41_site_engram'))}; st=prepare(m,L,seed)
            for k in('vj_hy41_site_en_mix','vj_hy41_site_engram'):
                if lost and k=='vj_hy41_site_engram': m.view(st,4)[:]=0
                for v in struct.unpack(f'<{len(L[k][7])//8}Q',L[k][7]): 
                    if v>=1<<40: m.get(v)
                save={a:b.copy() for a,b in m.seg.items()}; a=run(m,fn,L[k]); one={x:b.copy() for x,b in m.seg.items()}; s1=int(m.view(st,4)[0])
                for x,b in save.items(): m.seg[x][:]=b
                z=run(m,fn,L[k],k+'_t'); s2=int(m.view(st,4)[0]); same=[x for x in one if not np.array_equal(one[x],m.seg[x])]; wrote=any(not np.array_equal(save[x],one[x]) for x in one)
                planes=same
                ok=(s1==s2==1) if lost and (k.endswith('engram') and os.environ.get('ALL') or k.endswith('mix') and seed%2 or k.endswith('engram') and (seed%2==0 or seed==5)) else not same and s1==s2 and (wrote or seed%4==3)
                n+=1; bad+=not ok; us.setdefault((k,seed%4==3),[]).append((a['us'],z['us']))
                print(f'layer {l} card {c} seed {seed} {k[8:]:12s} {a["us"]:6.2f} -> {z["us"]:6.2f} us status {s1} {s2} differing buffers {len(same)} {"ok" if ok else "FAIL"}',flush=True)
for k,v in us.items(): print(k[0][8:],'earlier failure' if k[1] else '',*np.mean(v,0).round(2),'us, x4 =',round(4*float(np.subtract(*np.mean(v,0))),1),'us a step')
print(f'{n-bad} of {n} PASS'); sys.exit(bad!=0)
