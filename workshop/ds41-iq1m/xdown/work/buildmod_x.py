import re,os,subprocess,sys,shutil,hashlib,glob
from concurrent.futures import ThreadPoolExecutor as TP
X='/srv/dev/projects/ds41-iq1m/xdown/'; S=X+'src'; D=X+'work/eng/'+sys.argv[1]; G=X+'work/gate_build/vj_hsaco_gate'; W=D+'.tmp'
os.makedirs(D,exist_ok=True); os.makedirs(W,exist_ok=True)
C='/opt/rocm-6.4.1/'; env=dict(os.environ,TMPDIR=X+'work/gtmp',PATH=C+'bin:'+C+'lib/llvm/bin:'+os.environ['PATH'],ROCM_PATH=C)
t=open(S+'/cmake/hsaco_manifest.cmake').read(); M={}
for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)',t,re.M):
    f=re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)',m[3],re.S); M[m[1]]=(m[2],f[1].split() if f else [])
src=''.join(open(f).read() for f in glob.glob(S+'/core/ds41_iq1m_*.[ch]pp')+[S+'/tools/iq_prefill_decode.cpp'])
used={x for x in re.findall(r'(vj_[a-z0-9_]+)\.hsaco',src)}
used|={x for x in M if any(x.startswith(q) for q in re.findall(r'["/](vj_[a-z0-9_]+_)"',src))}
names=sorted(x for x in used if x in M)
extra=sorted(used-set(names))
prev={x[:-6] for x in os.listdir('/srv/dev/projects/ds41-iq1m/main/work/rf/mod') if x.endswith('.hsaco')}
print('named but not in manifest:',extra); print('old only:',sorted(prev-set(names))); print('new:',sorted(set(names)-prev))
ONLY=sys.argv[2] if len(sys.argv)>2 else ''
names=[n for n in names if ONLY in n]
def one(n):
    old='/srv/dev/projects/ds41-iq1m/main/work/rf/mod/'+n+'.hsaco'; out=f'{D}/{n}.hsaco'
    src,fl=M[n]; b=f'{W}/{n}.b'
    p=subprocess.run(['nice','-n19',C+'bin/hipcc','--genco','--offload-arch=gfx906','-O3','-fuse-cuid=none','-std=c++17','-I'+S,'-I'+S+'/include',*fl,'-o',b,S+'/'+src],env=env,capture_output=True,text=True)
    if p.returncode: return n,'COMPILE FAIL '+p.stderr[-300:]
    p=subprocess.run([C+'lib/llvm/bin/clang-offload-bundler','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--input='+b,'--output='+out,'--unbundle'],env=env,capture_output=True,text=True)
    if p.returncode: return n,'UNBUNDLE FAIL '+p.stderr[-200:]
    g=subprocess.run([G,out],env=env,capture_output=True,text=True)
    h=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()
    return n,('gate FAIL '+(g.stdout+g.stderr)[-250:] if g.returncode else 'ok')+(' same' if os.path.exists(old) and h(out)==h(old) else ' NEW')
for f in os.listdir(D):
    if f!='SHA256SUMS' and not (f.endswith('.hsaco') and f[:-6] in names):
        p=D+'/'+f
        if os.path.isfile(p): os.remove(p)
with TP(2) as ex: r=list(ex.map(one,names))
for n,s in r:
    if not s.startswith('ok same'): print(n,s)
print(len(r),'kernels,',sum(s=='ok same' for _,s in r),'unchanged,',sum(s=='ok NEW' for _,s in r),'new')
bad=[(n,s) for n,s in r if not s.startswith('ok')]
if bad: print('BUILD STOPPED:',bad); sys.exit(1)
if not ONLY:
    with open(D+'/SHA256SUMS','w') as f:
        for n in names:
            b=open(f'{D}/{n}.hsaco','rb').read(); f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}.hsaco\n')
    print('SHA256SUMS:',len(names),'kernel files')
# copy vj_kfd_base from main mod if present
if not os.path.exists(D+'/vj_kfd_base.hsaco') and os.path.exists('/srv/dev/projects/ds41-iq1m/main/work/rf/mod/vj_kfd_base.hsaco'):
    shutil.copy2('/srv/dev/projects/ds41-iq1m/main/work/rf/mod/vj_kfd_base.hsaco',D+'/vj_kfd_base.hsaco')
    h=hashlib.sha256(open(D+'/vj_kfd_base.hsaco','rb').read()).hexdigest(); n=os.path.getsize(D+'/vj_kfd_base.hsaco')
    with open(D+'/SHA256SUMS','a') as f: f.write(f'{h} {n} vj_kfd_base.hsaco\n')
