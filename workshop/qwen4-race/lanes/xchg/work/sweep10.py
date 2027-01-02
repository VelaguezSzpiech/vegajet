# Sweep counter scheduling, reduction tree implementation (same order), and width.
import os,pathlib,subprocess as sp
P=pathlib.Path; O=P(os.environ['TMPDIR']);R=P('/srv/dev/opt/therock-7.12')
s=P('src/ops/kernels/q4/vj_q4_xchg.hip').read_text();p=P('src/swarm-probe/early_out.cpp').read_text();g=P('src/ops/kernels/q4/vj_q4_gemv.hip').read_text()
s=s[s.index('extern "C" __global__ __launch_bounds__(576) void vj_q4_early_out'):s.index('extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_stripe')]
ks='';calls='';
for w in (9,10):
 for pre in (0,1):
  for tree in (0,1):
   name=f'tile_{w}_{pre}_{tree}';n=(128+w-1)//w
   if (w,pre,tree)==(9,0,0): continue
   k=s.replace('vj_q4_early_out',name).replace('bounds__(576)',f'bounds__({64*w})').replace('blockIdx.x/15',f'blockIdx.x/{n}').replace('blockIdx.x%15',f'blockIdx.x%{n}').replace('wg*18',f'wg*{w*2}').replace('REL)==14',f'REL)=={n-1}')
   if tree:k=k.replace('vjred::sum<8>(acc,64,lane);','acc[0]=row_sum8(acc,lane);')
   if pre:
    stage=k[k.index('        if (!tid) {'):k.index('\n    }\n}')]
    k=k[:k.index('        if (t+8>=g.M) break;')]+'    }\n}\n'
    stage=stage.replace('if (!tid)','else if (t && tid==512)').replace('a.done+t+stripe','a.done+(t-8)+stripe').replace('if (last && wave<8)','if (t && last && wave<8)').replace('m=t+wave','m=t-8+wave')
    k=k.replace('        if (t) __syncthreads();','        if (t) { __threadfence(); __syncthreads(); }').replace('        __syncthreads();\n#pragma unroll 1',stage+'\n#pragma unroll 1')
   ks+=k
   calls+=f'    {name}<<<{8*n},{w*64}>>>(e); if(hipDeviceSynchronize())return 9;\n'
   (O/(name+'.hip')).write_text(k)
p=p.replace('#include "ops/kernels/q4/vj_q4_gemv.hip"','#include "ops/kernels/q4/vj_q4_gemv.hip"\n'+ks)
p=p.replace('extern "C" __global__ __launch_bounds__(576) void vj_q4_out_rows', '\n'.join(l.split('{')[0]+'{}' for l in ks.splitlines() if l.startswith('extern "C"'))+'\nextern "C" __global__ __launch_bounds__(576) void vj_q4_out_rows')
p=p.replace('    down(ref,k.y);',calls+'    down(ref,k.y);')
(O/'sweep10.cpp').write_text(p)
sp.run(['nice','-n','19',R/'bin/hipcc','--offload-arch=gfx906','-fuse-cuid=none','-O3','-ffp-contract=off','-Isrc','-x','hip','-Wno-unused-value','-DGPU_PROBE','-std=c++20',O/'sweep10.cpp','-o',O/'sweep10',f'-Wl,-rpath,{R}/lib'],check=True)
