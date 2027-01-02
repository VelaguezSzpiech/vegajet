from pathlib import Path
import subprocess as sp,os
O=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg'); R=Path('/srv/dev/opt/therock-7.12'); env=dict(os.environ,TMPDIR=str(O),OPENBLAS_NUM_THREADS='1',SIM_WORKERS='3')
src=Path('src/ops/kernels/q4/vj_q4_xchg.hip').read_text(); probe=Path('work/ready.cpp').read_text()
sig=src.index('extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_stripe')
orig=src[src.index('    float x[8],ss=0;',sig):src.index('extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_int8')]
extra=Path('work/wide13.hiph').read_text()+orig
calls='  ar_wide13<<<dim3(4,m),256>>>(a); if(hipDeviceSynchronize())return 9;\n'
prog=probe.replace('int main(',extra+'\nint main(').replace('return 4;','return 4;\n'+calls)
(O/'wide13.cpp').write_text(prog)
sp.run(['nice','-n','19',R/'bin/hipcc','--offload-arch=gfx906','-fuse-cuid=none','-O3','-ffp-contract=off','-Isrc','-x','hip','-Wno-unused-value','-std=c++20',O/'wide13.cpp','-o',O/'wide13',f'-Wl,-rpath,{R}/lib'],check=True,env=env)
for m in (30,16):
 print('rows',m,flush=True)
 sp.run(['nice','-n','19','/srv/dev/projects/irongate/sim/forecast',O/'wide13',str(m)],env=env,check=True)
