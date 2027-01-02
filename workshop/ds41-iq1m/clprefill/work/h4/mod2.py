"""Compile single tile modules of ../src into PRE/mod and renew its sums: python3 -I addmod.py PRE NAME..."""
import re,os,subprocess,sys,hashlib
W='/srv/dev/projects/ds41-iq1m/clprefill/work';S=W[:-4]+'src';C='/opt/rocm-6.4.1/';D=f'{W}/{sys.argv[1]}/mod'
env=dict(os.environ,TMPDIR=W+'/tmp',PATH=C+'bin:'+C+'lib/llvm/bin:'+os.environ['PATH'],ROCM_PATH=C)
M={m[1]:(m[2],re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)',m[3],re.S)[1].split()) for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)',open(S+'/cmake/hsaco_manifest.cmake').read(),re.M) if 'FLAGS' in m[3]}
bad=0
for n in sys.argv[2:]:
    out=D+'/'+n+'.hsaco' if not os.environ.get('OUT') else os.environ['OUT']+'/'+n+'.hsaco';b=W+'/tmp/'+n+'.b';src,fl=M[n]
    p=subprocess.run(['nice','-n19',C+'bin/hipcc','--genco','--offload-arch=gfx906','-O3','-fuse-cuid=none','-std=c++17','-I'+S,'-I'+S+'/include',*fl,*os.environ.get("XF","").split(),'-o',b,os.environ.get('SRC',S+'/'+src)],env=env,capture_output=True,text=True)
    if p.returncode: print(n,'COMPILE FAIL',p.stderr[-900:]);bad=1;continue
    subprocess.run([C+'lib/llvm/bin/clang-offload-bundler','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--input='+b,'--output='+out,'--unbundle'],env=env,check=True)
    g=subprocess.run([W+'/pre29/build/vj_hsaco_gate',out],env=env,capture_output=True,text=True);print(n,'ok' if not g.returncode else 'gate FAIL '+(g.stdout+g.stderr)[-300:]);bad|=g.returncode
if not os.environ.get('OUT'):
    with open(D+'/SHA256SUMS','w') as f:
        for n in sorted(os.listdir(D)):
            if n.endswith('.hsaco'): b=open(D+'/'+n,'rb').read();f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}\n')
sys.exit(bad)
