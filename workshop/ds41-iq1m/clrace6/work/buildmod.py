# builds every kernel of rf/mod from main/src with the manifest flags, gates each one, 8 at a time
import re,os,subprocess,sys,shutil,hashlib
from concurrent.futures import ThreadPoolExecutor as TP
R='/srv/dev/projects/ds41-iq1m/main/'; S=os.environ.get('SRC',R+'src'); D='/srv/dev/projects/ds41-iq1m/clrace6/work/mod/'+sys.argv[1]; G=os.environ.get('GATEBIN',R+'work/rf/gatebin')+'/vj_hsaco_gate'; W=D+'.tmp'
os.makedirs(D,exist_ok=True); os.makedirs(W,exist_ok=True)
C='/opt/rocm-6.4.1/'; env=dict(os.environ,TMPDIR='/srv/dev/projects/ds41-iq1m/clrace6/work/tmp',PATH=C+'bin:'+C+'lib/llvm/bin:'+os.environ['PATH'],ROCM_PATH=C)
t=open(S+'/cmake/hsaco_manifest.cmake').read(); M={}
for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)',t,re.M):
    f=re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)',m[3],re.S); M[m[1]]=(m[2],f[1].split() if f else [])
# one source: every module that the engine or its tool loads, built with the flags of the manifest
import glob
src=''.join(open(f).read() for f in glob.glob(S+'/core/ds41_iq1m_*.[ch]pp')+[S+'/tools/iq_prefill_decode.cpp'])
used={x for x in re.findall(r'(vj_[a-z0-9_]+)\.hsaco',src)}
used|={x for x in M if any(x.startswith(q) for q in re.findall(r'["/](vj_[a-z0-9_]+_)"',src) if q!='vj_ds41_')} # names put together at run time
names=sorted(x for x in used if x in M)
extra=sorted(used-set(names)); prev={x[:-6] for x in os.listdir(R+'work/rf/mod') if x.endswith('.hsaco')}
print('named by the engine but not in the manifest:',extra); print('were in the old hand-made list only:',sorted(prev-set(names))); print('new:',sorted(set(names)-prev))
ONLY=sys.argv[2] if len(sys.argv)>2 else ''
names=[n for n in names if ONLY in n]
def one(n):
    old=R+f'work/rf/mod/{n}.hsaco'; out=f'{D}/{n}.hsaco'
    src,fl=M[n]; b=f'{W}/{n}.b'
    p=subprocess.run(['nice','-n19',C+'bin/hipcc','--genco','--offload-arch=gfx906','-O3','-fuse-cuid=none','-std=c++17','-I'+S,'-I'+S+'/include',*fl,'-o',b,S+'/'+src],env=env,capture_output=True,text=True)
    if p.returncode: return n,'COMPILE FAIL '+p.stderr[-300:]
    p=subprocess.run([C+'lib/llvm/bin/clang-offload-bundler','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--input='+b,'--output='+out,'--unbundle'],env=env,capture_output=True,text=True)
    if p.returncode: return n,'UNBUNDLE FAIL '+p.stderr[-200:]
    g=subprocess.run([G,out],env=env,capture_output=True,text=True)
    h=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()
    return n,('gate FAIL '+(g.stdout+g.stderr)[-250:] if g.returncode else 'ok')+(' same' if os.path.exists(old) and h(out)==h(old) else ' NEW')
for f in os.listdir(D):
    if not ONLY and (f=='SHA256SUMS' or f.endswith('.hsaco')) and f[:-6] not in names: os.remove(D+'/'+f) # stale output of an earlier build of this folder
with TP(2) as ex: r=list(ex.map(one,names))
for n,s in r:
    if not s.startswith('ok same'): print(n,s)
print(len(r),'kernels,',sum(s=='ok same' for _,s in r),'unchanged,',sum(s=='ok NEW' for _,s in r),'new')
bad=[(n,s) for n,s in r if not s.startswith('ok')]
if bad: print('BUILD STOPPED:',bad); sys.exit(1)
if not ONLY:
    # The optional baseline twin must pass the same gate and enter the generated manifest.
    twin=os.environ.get('CSA_BASELINE')
    if twin:
        name='vj_ds41_iq1m_csa_m6_f32.v0'
        out=f'{D}/{name}.hsaco'
        shutil.copyfile(twin,out)
        subprocess.run([G,out],env=env,check=True)
        names.append(name)
    with open(D+'/SHA256SUMS','w') as f:
        for n in names:
            b=open(f'{D}/{n}.hsaco','rb').read(); f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}.hsaco\n')
    print('SHA256SUMS:',len(names),'kernel files')
