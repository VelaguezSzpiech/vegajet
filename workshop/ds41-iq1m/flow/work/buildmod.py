# builds every kernel of a module folder from flow/src with the manifest flags, gates each one
import re,os,subprocess,sys,shutil,hashlib,glob
from concurrent.futures import ThreadPoolExecutor as TP
F='/srv/dev/projects/ds41-iq1m/flow/'
S=os.environ.get('SRC',F+'src'); D=F+'work/rf/'+sys.argv[1]
G=os.environ.get('GATEBIN',F+'work/build_cur')+'/vj_hsaco_gate'; W=D+'.tmp'
os.makedirs(D,exist_ok=True); os.makedirs(W,exist_ok=True)
C='/opt/rocm-6.4.1/'; env=dict(os.environ,TMPDIR=F+'work/gtmp',HOME=F+'work',
    PATH=C+'bin:'+C+'lib/llvm/bin:'+os.environ['PATH'],ROCM_PATH=C)
t=open(S+'/cmake/hsaco_manifest.cmake').read(); M={}
for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)',t,re.M):
    f=re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)',m[3],re.S); M[m[1]]=(m[2],f[1].split() if f else [])
src=''.join(open(f).read() for f in glob.glob(S+'/core/ds41_iq1m_*.[ch]pp')+[S+'/tools/iq_prefill_decode.cpp'])
used={x for x in re.findall(r'(vj_[a-z0-9_]+)\.hsaco',src)}
used|={x for x in M if any(x.startswith(q) for q in re.findall(r'["/](vj_[a-z0-9_]+_)"',src))}
names=sorted(x for x in used if x in M)
extra=sorted(used-set(names))
print('named by the engine but not in the manifest:',extra)
ONLY=sys.argv[2] if len(sys.argv)>2 else ''
build_names=[n for n in names if ONLY in n]
def one(n):
    src,fl=M[n]; out=f'{D}/{n}.hsaco'; b=f'{W}/{n}.b'
    p=subprocess.run(['nice','-n19',C+'bin/hipcc','--genco','--offload-arch=gfx906','-O3','-fuse-cuid=none','-std=c++17','-I'+S,'-I'+S+'/include',*fl,'-o',b,S+'/'+src],env=env,capture_output=True,text=True)
    if p.returncode: return n,'COMPILE FAIL '+p.stderr[-300:]
    p=subprocess.run([C+'lib/llvm/bin/clang-offload-bundler','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--input='+b,'--output='+out,'--unbundle'],env=env,capture_output=True,text=True)
    if p.returncode: return n,'UNBUNDLE FAIL '+p.stderr[-200:]
    g=subprocess.run([G,out],env=env,capture_output=True,text=True)
    return n,('gate FAIL '+(g.stdout+g.stderr)[-250:] if g.returncode else 'ok')
for f in os.listdir(D):
    if not ONLY and (f=='SHA256SUMS' or f.endswith('.hsaco')) and f[:-6] not in names: os.remove(D+'/'+f)
if not ONLY:
    with open(D+'/SHA256SUMS','w') as f:
        for n in names:
            if os.path.exists(f'{D}/{n}.hsaco'):
                b=open(f'{D}/{n}.hsaco','rb').read(); f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}.hsaco\n')
with TP(4) as ex: r=list(ex.map(one,build_names))
for n,s in r:
    if s!='ok': print(n,s)
print(len(r),'kernels built, bad=',sum(s!='ok' for _,s in r))
bad=[(n,s) for n,s in r if s!='ok']
if bad: sys.exit(1)
# always rewrite SHA256SUMS over every .hsaco present so the list matches the folder
want=sorted(n for n in names if os.path.exists(f'{D}/{n}.hsaco'))
with open(D+'/SHA256SUMS','w') as f:
    for n in want:
        b=open(f'{D}/{n}.hsaco','rb').read(); f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}.hsaco\n')
print('SHA256SUMS:',len(want),'kernel files')
