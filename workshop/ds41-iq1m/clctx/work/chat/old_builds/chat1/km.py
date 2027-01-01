# km.py : modules rebuilt from the sources of this commit against the module files in use (after clrace3's work/audit_ship/km.py). Argument: part of the source name, empty = all
import re,os,subprocess,sys,concurrent.futures as cf
from collections import Counter
T='/srv/dev-bulk/builds/ds41-iq1m-clctx/'; S=T+'ship'; G='/srv/dev-bulk/builds/ds41-iq1m-clprefill/merge'; M=T+'ship1/mod/'; O=T+'chat1/km/'
reg={}
for m in re.finditer(r'^\s*vj_hsaco_register\(([^)]*)\)',open(S+'/cmake/hsaco_manifest.cmake').read(),re.M):
    d={}; k=None
    for x in m[1].split():
        if x in('NAME','SRC','LANE','FLAGS','WHEN_EXISTS','MISSING_MESSAGE'): k=x; d[k]=[]
        else: d[k].append(x)
    reg[d['NAME'][0]]=(d['SRC'][0],d.get('FLAGS',[]))
def make(n,root,o):
    src,fl=reg[n]; e=dict(os.environ,TMPDIR=T+'tmp')
    for c in (['hipcc','--genco','--offload-arch=gfx906','-O3','-fuse-cuid=none','-I',root,*fl,'-o',o+'.b',root+'/'+src],['/opt/rocm/llvm/bin/clang-offload-bundler','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--input='+o+'.b','--output='+o,'--unbundle']):
        r=subprocess.run(c,capture_output=True,text=True,env=e)
        if r.returncode: return None
    a=open(o,'rb').read(); os.remove(o+'.b'); os.remove(o); return a
def one(n):
    a=make(n,S,O+n); return n,'no build' if a is None else 'same as in use' if a==open(M+n+'.hsaco','rb').read() else 'other than in use, same as staging source' if a==make(n,G,O+n+'.s') else 'DIFFERENT'
want=sys.argv[1] if len(sys.argv)>1 else ''; names=[f[:-6] for f in sorted(os.listdir(M)) if f.endswith('.hsaco')]
no=[n for n in names if n not in reg]; todo=[n for n in names if n in reg and want in reg[n][0]]
with cf.ThreadPoolExecutor(8) as x: R=list(x.map(one,todo))
print('modules',len(todo),dict(Counter(v for _,v in R)),'| not registered:',no); [print(n,v) for n,v in R if v!='same as in use']
