import re,os,subprocess,sys,concurrent.futures as cf
B='/srv/dev-bulk/builds/ds41-iq1m-clrace3/'; S=B+'audit_chat/src'; M='/srv/dev-bulk/builds/ds41-iq1m-clctx/chat2/mod/'
t=open(S+'/cmake/hsaco_manifest.cmake').read(); reg={}
for m in re.finditer(r'^\s*vj_hsaco_register\(([^)]*)\)',t,re.M):
    w=m[1].split(); d={}; k=None
    for x in w:
        if x in('NAME','SRC','LANE','FLAGS','WHEN_EXISTS','MISSING_MESSAGE'): k=x; d[k]=[]
        else: d[k].append(x)
    reg[d['NAME'][0]]=(d['SRC'][0],d.get('FLAGS',[]))
names=sorted(f[:-6] for f in os.listdir(M) if f.endswith('.hsaco')); no=[n for n in names if n not in reg]; print('modules',len(names),'not registered under this name:',no)
def one(n):
    src,fl=reg[n]; o=B+f'chk/km2/{n}'; e=dict(os.environ,TMPDIR=B+'tmp')
    r=subprocess.run(['nice','hipcc','--genco','--offload-arch=gfx906','-O3','-fuse-cuid=none','-I',S,*fl,'-o',o+'.b',S+'/'+src],capture_output=True,text=True,env=e)
    if r.returncode: return n,'COMPILE '+r.stderr[-200:]
    r=subprocess.run(['/opt/rocm/llvm/bin/clang-offload-bundler','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--input='+o+'.b','--output='+o+'.hsaco','--unbundle'],capture_output=True,text=True,env=e)
    if r.returncode: return n,'BUNDLE '+r.stderr[-200:]
    a=open(o+'.hsaco','rb').read(); os.remove(o+'.b'); return n,'same' if a==open(M+n+'.hsaco','rb').read() else 'DIFF'
with cf.ThreadPoolExecutor(14) as x: R=list(x.map(one,[n for n in names if n in reg]))
from collections import Counter; print(Counter(v.split()[0] for _,v in R)); [print(n,v[:300],reg[n]) for n,v in R if v!='same']
