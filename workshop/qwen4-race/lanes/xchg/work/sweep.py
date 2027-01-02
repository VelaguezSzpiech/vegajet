# Sweep the raw-input block size independently of runtime source. Only run the simulator.
from pathlib import Path
import subprocess as sp,os
O=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg'); R=Path('/srv/dev/opt/therock-7.12'); env=dict(os.environ,TMPDIR=str(O),OPENBLAS_NUM_THREADS='1',SIM_WORKERS='3')
source=Path('src/ops/kernels/q4/vj_q4_xchg.hip').read_text(); probe=Path('src/swarm-probe/raw_inputs.cpp').read_text()
for threads in (128,256,512):
 kernel=source[:source.index('namespace split_ar')].replace('__launch_bounds__(256)',f'__launch_bounds__({threads})').replace('blockIdx.x*256',f'blockIdx.x*{threads}')
 prog=probe.replace('#include "ops/kernels/q4/vj_q4_xchg.hip"',kernel).replace('dim3(kD/512,m),256',f'dim3(kD/{threads*2},m),{threads}')
 (O/'sweep.cpp').write_text(prog)
 sp.run(['nice','-n','19',R/'bin/hipcc','--offload-arch=gfx906','-fuse-cuid=none','-O3','-ffp-contract=off','-Isrc','-x','hip','-Wno-unused-value','-DGPU_PROBE','-std=c++20',O/'sweep.cpp','-o',O/'sweep',f'-Wl,-rpath,{R}/lib'],check=True,env=env)
 for m in (16,30):
  p=sp.run(['nice','-n','19','timeout','105','/srv/dev/projects/irongate/sim/forecast',O/'sweep',str(m),O/'sample.bin'],capture_output=True,env=env,text=True)
  print('threads',threads,'M',m,'rc',p.returncode,p.stdout,p.stderr,flush=True)
