# Build all geometry-preserving versions and benchmark together with current split and first stripe.
from pathlib import Path
import subprocess as sp,os
O=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg'); R=Path('/srv/dev/opt/therock-7.12'); env=dict(os.environ,TMPDIR=str(O),OPENBLAS_NUM_THREADS='1',SIM_WORKERS='3')
src=Path('src/ops/kernels/q4/vj_q4_xchg.hip').read_text(); probe=Path('work/ready.cpp').read_text()
orig=src[src.index('extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_stripe'):src.index('extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_int8')]
extra='namespace split_ar {\n'+Path('work/wide5.hiph').read_text()+'\n}\n'; calls=''
for name,wide,vote,first in [('pair',1,1,0),('both',2,1,0),('bothb',2,1,0),('pairb',1,1,0),('bothbi',2,1,0),('pairbi',1,1,0),('pairi',1,1,0),('bothi',2,1,0)]:
 k=orig.replace('vj_q4_ar_stripe','ar_'+name)
 if first:k=k.replace('sender=s==wave','sender=s==0')
 if vote:k=k[:k.index('    if (!lane) squares[wave]')]+'''    if (!lane) squares[wave]=ok ? ss : -1.f;
    __syncthreads();
    if (squares[0]<0 || squares[1]<0 || squares[2]<0 || squares[3]<0) return;
'''+k[k.index('#pragma unroll\n    for (unsigned i=0;i<8;i++) res'):]
 if wide:k=k.replace('''        lo=get(a.ar.rx[0]+row+512,t,~salt,a.ar.status,ok);
        hi=get(a.ar.rx[2]+row+512,t,~salt,a.ar.status,ok);''','''        get2(a.ar.rx[0]+row+512,a.ar.rx[2]+row+512,t,~salt,a.ar.status,ok,lo,hi);''')
 if wide==2:k=k.replace('''        uint64_t peer=get(a.ar.rx[other]+row,t,salt,a.ar.status,ok);
        uint64_t middle=a.ar.half ? get(a.ar.rx[1]+row,t,salt,a.ar.status,ok) : 0;''','''        uint64_t peer,middle=0;
        if (a.ar.half) get2(a.ar.rx[other]+row,a.ar.rx[1]+row,t,salt,a.ar.status,ok,peer,middle);
        else peer=get(a.ar.rx[other]+row,t,salt,a.ar.status,ok);''')
 if 'b' in name[4:]:k=k.replace('''#pragma unroll
    for (unsigned i=0;i<8;i++) {
        unsigned j=i*256+t;
        residual[j]=res[j]; gamma[j]=norm[j];
    }''','''    const Srd sr=make_srd(res,4*kD),sn=make_srd(norm,4*kD);
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        residual[i*256+t]=buf_ld<float>(sr,t*4,i*1024);
        gamma[i*256+t]=buf_ld<float>(sn,t*4,i*1024);
    }''')
 if name.endswith('i'):k=k.replace('        Q4_SCHED_BARRIER();','        if (i&1) Q4_SCHED_BARRIER();')
 extra+=k; calls+=f'  ar_{name}<<<dim3(4,m),256>>>(a); if(hipDeviceSynchronize())return 9;\n'
 (O/(name+'.hiph')).write_text(k)
prog=probe.replace('int main(',extra+'\nint main(').replace('return 4;','return 4;\n'+calls)
(O/'sweep5.cpp').write_text(prog)
sp.run(['nice','-n','19',R/'bin/hipcc','--offload-arch=gfx906','-fuse-cuid=none','-O3','-ffp-contract=off','-Isrc','-x','hip','-Wno-unused-value','-std=c++20',O/'sweep5.cpp','-o',O/'sweep5',f'-Wl,-rpath,{R}/lib'],check=True,env=env)
for m in (30,16):
 print('rows',m,flush=True)
 sp.run(['nice','-n','19','/srv/dev/projects/irongate/sim/forecast',O/'sweep5',str(m)],env=env,check=True)
