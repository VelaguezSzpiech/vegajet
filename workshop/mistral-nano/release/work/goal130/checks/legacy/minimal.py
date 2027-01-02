from pathlib import Path
import os,subprocess,sys,hashlib,concurrent.futures
S=Path(os.environ['S']);N=Path(os.environ['N']);L=Path(os.environ['L']);R=Path(os.environ['R'])
source=Path('ops/kernels/m5n')
def git(*args):
 return subprocess.check_output(['git','-C',str(S),*map(str,args)])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generation(rev,selected=None,overrides=None):
 root=L/rev;root.mkdir(exist_ok=True)
 d=root/source;d.mkdir(parents=True,exist_ok=True)
 revname='f2bb092f'
 for name in ('vj_m5n_attn_body.hiph','vj_m5n_moe_prefill.hip','vj_m5n_gemm_q8.hip'):
  (d/name).write_bytes(git('show',revname+':'+str(source/name)))
 for k,v in (overrides or {}).items():(d/k).write_bytes(git('show',v+':'+str(source/k)))
 def run(name):
  src=d/(name.removeprefix('long20_').removesuffix('.co')+'.hip')
  if not src.is_file():src=S/source/src.name
  bundle=root/(name+'.hsaco');out=root/name
  cmd=[R/'bin/hipcc','--offload-arch=gfx906','--genco','-fuse-cuid=none','-O3','-std=c++17','-I'+str(root),'-I'+str(S),'-DM5N_LONG_SWARM','-I'+str(S/source),'-x','hip',src,'-o',bundle]
  extract=[R/'lib/llvm/bin/clang-offload-bundler','--type=o','--unbundle','--input='+str(bundle),'--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--output='+str(out)]
  with (root/(name+'.log')).open('wb') as f:
   for c in (cmd,extract):
    if subprocess.run(c,stdout=f,stderr=f).returncode:
     print('COMPILE FAILED',rev,name,flush=True);return
  success=sha(out)==sha(N/name)
  print('MATCH' if success else 'DIFF',rev,name,sha(out),flush=True)
 names=[s.split(':')[0] for s in Path('../compare.log').read_text().splitlines() if s.startswith('long') and (not selected or s.split(':')[0] in selected)]
 with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(run,names))
if __name__=='__main__':generation(sys.argv[1],sys.argv[2:])
