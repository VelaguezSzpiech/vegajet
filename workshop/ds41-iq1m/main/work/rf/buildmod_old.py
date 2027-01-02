# builds every kernel of rf/mod from main/src with the manifest flags, gates each one, 8 at a time
import re,os,subprocess,sys,shutil,hashlib
from concurrent.futures import ThreadPoolExecutor as TP
R='/srv/dev/projects/ds41-iq1m/main/'; S=R+'src'; D=R+'work/rf/'+sys.argv[1]; G=R+'work/rf/gatebin/vj_hsaco_gate'; W=D+'.tmp'
os.makedirs(D,exist_ok=True); os.makedirs(W,exist_ok=True)
C='/opt/rocm-6.4.1/'; env=dict(os.environ,TMPDIR=R+'work/gtmp',PATH=C+'bin:'+C+'lib/llvm/bin:'+os.environ['PATH'],ROCM_PATH=C)
t=open(S+'/cmake/hsaco_manifest.cmake').read(); M={}
for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)',t,re.M):
    f=re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)',m[3],re.S); M[m[1]]=(m[2],f[1].split() if f else [])
names=[x[:-6] for x in sorted(os.listdir(R+'work/rf/mod')) if x.endswith('.hsaco')]
ONLY=sys.argv[2] if len(sys.argv)>2 else ''
names=[n for n in names if ONLY in n]
def one(n):
    old=R+f'work/rf/mod/{n}.hsaco'; out=f'{D}/{n}.hsaco'
    if n not in M: shutil.copy(old,out); return n,'COPIED (not in manifest)'
    src,fl=M[n]; b=f'{W}/{n}.b'
    p=subprocess.run(['nice','-n19',C+'bin/hipcc','--genco','--offload-arch=gfx906','-O3','-fuse-cuid=none','-std=c++17','-I'+S,'-I'+S+'/include',*fl,'-o',b,S+'/'+src],env=env,capture_output=True,text=True)
    if p.returncode: return n,'COMPILE FAIL '+p.stderr[-300:]
    p=subprocess.run([C+'lib/llvm/bin/clang-offload-bundler','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--input='+b,'--output='+out,'--unbundle'],env=env,capture_output=True,text=True)
    if p.returncode: return n,'UNBUNDLE FAIL '+p.stderr[-200:]
    g=subprocess.run([G,out],env=env,capture_output=True,text=True)
    h=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()
    return n,('gate FAIL '+(g.stdout+g.stderr)[-250:] if g.returncode else 'ok')+(' same' if h(out)==h(old) else ' NEW')
with TP(8) as ex: r=list(ex.map(one,names))
for n,s in r:
    if not s.startswith('ok same'): print(n,s)
print(len(r),'kernels,',sum(s=='ok same' for _,s in r),'unchanged,',sum(s=='ok NEW' for _,s in r),'new')
