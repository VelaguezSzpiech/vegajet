# Synthetic ready-cell local timing screen, no PCIe timing claim. Include exact stock kernel as control.
from pathlib import Path
import subprocess as sp,os
O=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg'); R=Path('/srv/dev/opt/therock-7.12'); env=dict(os.environ,TMPDIR=str(O),OPENBLAS_NUM_THREADS='1',SIM_WORKERS='3')
src=Path('src/ops/kernels/q4/vj_q4_xchg.hip').read_text(); probe=Path('work/ready.cpp').read_text()
orig=src[src.index('extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_stripe'):src.index('extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_int8')]
extra=''; calls=''
for name,rank,both,ilp in [('r0',0,0,2),('r1',1,0,2),('r0_pair',0,1,2),('r1_wide',1,1,2),('r0_pair4',0,1,4),('r1_wide4',1,1,4),('r0_pair8',0,1,8),('r1_wide8',1,1,8)]:
 k=orig.replace('vj_q4_ar_stripe','ar_'+name).replace('me=a.ar.me',f'me={rank}u').replace('if (i&1) Q4_SCHED_BARRIER();',f'if ((i%{ilp})=={ilp-1}) Q4_SCHED_BARRIER();')
 if rank==1 and both:
  start=k.index('    if (sender && (me!=1');end=k.index('    Q4_SCHED_BARRIER();',start)
  k=k[:start]+'''    if ((s&1)==(wave&1) && a.ar.half && m>=a.ar.seq) {
        const unsigned p=Q4_UNIFORM(s&2);
        uint64_t data=pack4(src+p*128);
        auto* tx=a.ar.tx[p]+row;
        __builtin_nontemporal_store(data,tx+t);
        uint64_t sum=stamp(data,lane,salt);
        if(!lane) __builtin_nontemporal_store(sum,tx+256+wave);
    }
'''+k[end:]
 if rank==0 and both:
  k=k.replace('''        uint64_t peer=get(a.ar.rx[other]+row,t,salt,a.ar.status,ok);
        uint64_t middle=a.ar.half ? get(a.ar.rx[1]+row,t,salt,a.ar.status,ok) : 0;''','''        uint64_t peer,middle=0;
        if (a.ar.half) get2(a.ar.rx[other]+row,a.ar.rx[1]+row,t,salt,a.ar.status,ok,peer,middle);
        else peer=get(a.ar.rx[other]+row,t,salt,a.ar.status,ok);''')
 extra+=k; calls+=f'  if (me=={rank}) {{ar_{name}<<<dim3(4,m),256>>>(a); if(hipDeviceSynchronize())return 9;}}\n'
prog=probe.replace('int main(',extra+'\nint main(').replace('return 4;','return 4;\n'+calls)
(O/'schedule13.cpp').write_text(prog)
sp.run(['nice','-n','19',R/'bin/hipcc','--offload-arch=gfx906','-fuse-cuid=none','-O3','-ffp-contract=off','-Isrc','-x','hip','-Wno-unused-value','-std=c++20',O/'schedule13.cpp','-o',O/'schedule13',f'-Wl,-rpath,{R}/lib'],check=True,env=env)
for m in (30,16):
 print('rows',m,flush=True)
 sp.run(['nice','-n','19','/srv/dev/projects/irongate/sim/forecast',O/'schedule13',str(m)],env=env,check=True)
