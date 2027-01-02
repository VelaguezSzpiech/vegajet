import re,os,subprocess,sys,hashlib,glob
from concurrent.futures import ThreadPoolExecutor as TP
S=sys.argv[3]
D=os.path.abspath(sys.argv[1]); G=os.path.abspath(sys.argv[2])
C='/opt/rocm-6.4.1/'
W=D+'.tmp'; os.makedirs(D,exist_ok=True); os.makedirs(W,exist_ok=True)
env=dict(os.environ,TMPDIR='/srv/dev-bulk/builds/ds41-iq1m-clprefill/tmp',PATH=C+'bin:'+C+'lib/llvm/bin:'+os.environ['PATH'],ROCM_PATH=C)
os.makedirs(env['TMPDIR'],exist_ok=True)
t=open(S+'/cmake/hsaco_manifest.cmake').read(); M={}
for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)',t,re.M):
    f=re.search(r'\bFLAGS\b(.*?)(?:\bWHEN_EXISTS\b|\bLANE\b|$)',m[3],re.S); M[m[1]]=(m[2],f[1].split() if f else [])
# module set derived from the modules the engine/tool can load (plus FlowVerify optional gu_m6s1)
fs=['core/ds41_iq1m_kfd_backend.cpp','core/ds41_iq1m_runtime.cpp','core/ds41_iq1m_prefill_engine.hpp',
    'core/ds41_iq1m_prefill_m6.hpp','core/ds41_iq1m_prefill_flow_m6.hpp','tools/iq_prefill_decode.cpp','core/ds41_iq1m_tile.hpp']
s='\n'.join(open(S+'/'+f).read() for f in fs if os.path.exists(S+'/'+f))
mods=set(m[:-6] for m in re.findall(r'([A-Za-z0-9_]+\.hsaco)"',s))
mods.update(n for n in M if n.startswith(('vj_ds41_iq1m_gu_m6s1_f32_','vj_ds41_tile_'))); mods.add('vj_ds41_iq1m_prefill_hc8')
src=''.join(open(f).read() for f in glob.glob(S+'/core/ds41_iq1m_*.[ch]pp')+[S+'/tools/iq_prefill_decode.cpp',S+'/tools/iq_tile_prefill.cpp'])
used=set(re.findall(r'(vj_[a-z0-9_]+)\.hsaco',src)); used|={x for x in M if any(x.startswith(q) for q in re.findall(r'["/](vj_[a-z0-9_]+_)"',src))}
print('named by the engine, not in the manifest:',sorted(used-set(M))); mods|=used
sel=sorted((n,M[n]) for n in mods if n in M)
print('building',len(sel),'modules from manifest')
def one(item):
    n,(src,fl)=item; b=f'{W}/{n}.b'; out=f'{D}/{n}.hsaco'
    p=subprocess.run(['nice','-n19',C+'bin/hipcc','--genco','--offload-arch=gfx906','-O3','-fuse-cuid=none','-std=c++17','-I'+S,'-I'+S+'/include',*fl,'-o',b,S+'/'+src],env=env,capture_output=True,text=True)
    if p.returncode: return n,'COMPILE FAIL '+p.stderr[-500:]
    p=subprocess.run([C+'lib/llvm/bin/clang-offload-bundler','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--input='+b,'--output='+out,'--unbundle'],env=env,capture_output=True,text=True)
    if p.returncode: return n,'UNBUNDLE FAIL '+p.stderr[-300:]
    g=subprocess.run([G,out],env=env,capture_output=True,text=True)
    if g.returncode: return n,'gate FAIL '+(g.stdout+g.stderr)[-300:]
    return n,'ok'
with TP(2) as ex: r=list(ex.map(one,sel))
bad=[(n,s) for n,s in r if s!='ok']
seen={}
for n,_ in sel: # two modules from different flags must not be the same bytes
    f=D+'/'+n+'.hsaco'
    if os.path.exists(f): seen.setdefault(hashlib.sha256(open(f,'rb').read()).hexdigest(),[]).append(n)
bad+=[(v[0],'SAME BYTES as '+' '.join(v[1:])) for v in seen.values() if len(v)>1]
for n,s in bad[:10]: print(n,s)
with open(D+'/SHA256SUMS','w') as f:
    for n in sorted(os.listdir(D)):
        if not n.endswith('.hsaco'): continue
        b=open(D+'/'+n,'rb').read(); f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}\n')
print(len(r),'kernels,',len(bad),'failed')
sys.exit(1 if bad else 0)
