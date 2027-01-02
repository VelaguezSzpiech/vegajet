# Sweep rollback task width in a scratch source, retaining the control and published candidate.
import os,subprocess as sp
from pathlib import Path
O=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg'); R=Path('/srv/dev/opt/therock-7.12'); env=dict(os.environ,TMPDIR=str(O),OPENBLAS_NUM_THREADS='1',SIM_WORKERS='3')
s=Path('src/ops/kernels/q4/vj_q4_xchg.hip').read_text();p=Path('src/swarm-probe/back_batch.cpp').read_text()
s=s[s.index('#if defined(Q4_EMU) || !defined(__HIP_DEVICE_COMPILE__)'):s.index('namespace xchg {')]
ks='';calls=''
for w in (64,128,512):
 name='back'+str(w);ks+=s.replace('vj_q4_back_batch',name).replace('256',str(w)).replace('^'+str(w)+'u','^256u')
 calls+=f'    {name}<<<dim3(cuts ? gx*256/{w} : 1,gy),{w}>>>(a); if(hipDeviceSynchronize())std::exit(5);\n'
# Counter toggles each invocation, restore pending before each measurement.
calls=calls.replace('    back','    if(hipMemcpy(rank.d_pend_n,pending.data(),pending.size()*4,hipMemcpyHostToDevice))std::exit(6);\n    back')
p=p.replace('void test(U n',ks+'\nvoid test(U n').replace('    vj_q4_back_batch<<<',calls+'    if(hipMemcpy(rank.d_pend_n,pending.data(),pending.size()*4,hipMemcpyHostToDevice))std::exit(6);\n    vj_q4_back_batch<<<')
(O/'bsweep.cpp').write_text(p)
sp.run(['nice','-n','19',R/'bin/hipcc','--offload-arch=gfx906','-fuse-cuid=none','-O3','-ffp-contract=off','-Isrc','-x','hip','-Wno-unused-value','-DGPU_PROBE','-std=c++20',O/'bsweep.cpp','-o',O/'bsweep',f'-Wl,-rpath,{R}/lib'],check=True,env=env)
for n,c in [(30,2),(16,1)]:
 sp.run(['nice','-n','19','/srv/dev/projects/irongate/sim/forecast',O/'bsweep',str(n),str(c)],env=env,check=True)
