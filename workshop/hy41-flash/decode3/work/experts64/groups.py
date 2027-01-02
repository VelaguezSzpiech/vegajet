# groups.py   best number of groups per form and tile size against the number of tiles. Chains on 60 units; a SIMD with k live waves needs bare*((k*a)^4+b^4)^(1/4) for one tile of each.
# a, b fitted per direction, format, size on simulated launches (d6476e8ccf61). Then real counts at 128 and 256 rows. DERIVED from SIMULATED
import sys,io,re,glob,struct,contextlib,collections,json
import numpy as np
from scipy.optimize import least_squares
with contextlib.redirect_stdout(io.StringIO()): exec(open('r128.py').read().split('# robustness')[0])
E_=M.E; KEEP=M.KEEP; fm={3:('iq2xxs','iq3xxs'),10:('iq2s','iq3s'),17:('iq3xxs','iq3s'),20:('iq3s','iq4xs'),30:('iq4xs','iq4xs')}
V={}; L_={'iq4xs':0,'iq3s':2176,'iq3xxs':1152,'iq2s':8320,'iq2xxs':2176}
import subprocess
for mod in ('expert','wide'):
    t=subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-readelf','--notes',f'/srv/dev-bulk/builds/hy41/decode3/one/mod/vj_hy41_prefill_{mod}.hsaco'],capture_output=True,text=True).stdout
    for q in re.finditer(r'\.name: +(vj_hy41_pre_(up|down)_(\w+?)_v[79]_t(\d))\n.*?\.vgpr_count: +(\d+)',t,re.S): V[q[2],q[3],int(q[4])]=int(q[5])
def places(d,f,t): k=min(10,256//(-(-V[d,f,t]//4)*4)); return min(k,65536//L_[f]) if L_[f] else k
def bare(d,f,t): o=O.get(f'{d}_{f}_{t}') or O[f'up_{f}_{t}']; return (6 if d=='up' else 2)*(o['valu']+o['mac'])*CY
def run(groups,G,pl,a,b):      # time in units of bare: groups = tiles*per work pieces, G chains; unit with most work decides
    if groups<=0: return 0.
    G=min(G,groups); worst=0.; seen=set()
    for u_ in range(60):
        ch=[(groups-g+G-1)//G for g in range(u_,G,60)]
        if not ch or tuple(ch) in seen: continue
        seen.add(tuple(ch)); live=[float(c) for c in ch[:pl]]; todo=ch[pl:]; t=0.
        while live:
            k=len(live); s=((k*a)**4+b**4)**.25; m_=min(live); t+=m_*s; live=[z-m_ for z in live if z-m_>1e-9]
            while todo and len(live)<pl: live.append(float(todo.pop(0)))
        worst=max(worst,t)
    return worst
f_=open('/srv/dev-bulk/builds/hy41/decode3/one/one.bin','rb'); f_.read(16); C={}
for _ in range(5):
    h=struct.unpack('<5I',f_.read(20)); f_.read(32); ids=np.frombuffer(f_.read(32768),np.uint32).reshape(8,1024); f_.read(h[1]*4)
    for bt in (0,6): n_=np.bincount(ids[bt],minlength=512); r_=n_%8; C[h[0],bt]={8:int((n_//8).sum()+(r_>4).sum()),4:int(((r_==3)|(r_==4)).sum()),2:int((r_==2).sum()),1:int((r_==1).sum())}
    f_.seek(h[1]*sum((6*512*BY[fm[h[0]][0]]*2,1536*2*BY[fm[h[0]][1]])),1)
D=collections.defaultdict(set)
for p in glob.glob('/srv/dev-bulk/builds/hy41/decode3/o*/replay_*_*.log')+glob.glob('/srv/dev-bulk/builds/hy41/decode3/once/[lg]*.log')+glob.glob('/srv/dev-bulk/builds/hy41/decode3/once/stall_*.log'):
    q=re.search(r'_(\d+)_?(e[ud]\d|[06][ud])\.log$',p)
    if not q: continue
    l_,w=int(q[1]),q[2]; tx=open(p).read()
    if '\nrc=0' not in tx: continue
    if w[0]=='e': k=re.search(r'CASE .*: (\d+) (\d+) (\d+) (\d+) tiles',tx); c=dict(zip((8,4,2,1),map(int,k.groups())))
    else: c=C[l_,int(w[0])]
    for q in re.finditer(r'^vj_hy41_pre_(up|down)_(\w+?)_v[79]_t(\d) +(\d+) +\d+ +([\d.]+)',tx,re.M):
        d,ff,t_=q[1],q[2],int(q[3]); D[d,ff,t_].add((c[t_]*(4 if d=='up' else 6),int(q[4]),float(q[5])))
F={}; err=[]
for k in sorted(D):
    pts=[z for z in D[k] if z[0]>0]; bb=bare(*k); pl=places(*k)
    g_=lambda x:[(1.8+bb*run(n_,G_,pl,*x)-us)/us for n_,G_,us in pts]+[.02*(x[0]-1.12),.02*(x[1]-2.5)]
    best=min((least_squares(g_,x0,bounds=([1,.5],[2,12])) for x0 in ([1.1,2.],[1.1,4.],[1.2,6.])),key=lambda r_:r_.cost); F[k]=best.x; e=np.array(g_(best.x))[:-2]; err+=list(e); print(k,'places',pl,'points',len(pts),'a %.2f b %.2f'%tuple(best.x),'largest error %.1f %%'%(100*abs(e).max()))
print('all points: mean error %.1f %%, worst %.1f %%'%(100*np.mean(np.abs(err)),100*np.max(np.abs(err))))
json.dump({'_'.join(map(str,k)):list(x) for k,x in F.items()},open('groups.json','w'))
