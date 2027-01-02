# Compile loop layout variants and keep only those meeting the register gate.
from pathlib import Path
import subprocess as sp,os
w=Path(__file__).absolute().parent
os.chdir(w.parent/'src')
o=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/mix');r=Path('/srv/dev/opt/therock-7.12');os.environ.update(TMPDIR=str(o/'tmp'),VEGAJET_ROCM_PATH=str(r),SIM_WORKERS='3',SIM_MEM_GB='6')
base=Path('ops/kernels/q4/vj_q4_mix.hip').read_text();f=o/'trial.hip';obj=o/'trial.co';fat=o/'trial.hsaco'
for j in range(8):
 s=base
 if j&1:s=s.replace('    group.template operator()<4>(0);\n    group.template operator()<4>(4);','#pragma unroll 1\n    for(uint32_t off=0;off<8;off+=4) group.template operator()<4>(off);')
 if j&2:s=s.replace('            int32_t lo[2]; const uint4 x0=x[off+i][g];','''            uint32_t lg=g;
#ifndef Q4_EMU
            if(i) asm("" : "+v"(lg) : "v"(dot[0][(i-1)>>1]), "v"(dot[1][(i-1)>>1]));
#endif
            int32_t lo[2]; const uint4 x0=x[off+i][lg];''').replace('x1=x[off+i][g+8]; const float sc=d[off+i][g];','x1=x[off+i][lg+8]; const float sc=d[off+i][lg];')
 if j&4:s=s.replace('    if(wide) group.template operator()<2>(8);\n#pragma unroll 1','    if(wide) group.template operator()<2>(8);\n    Q4_SCHED_BARRIER();\n#pragma unroll 1').replace('pos]=sigmoid_dev(total);','pos]=sigmoid_dev(total);\n        Q4_SCHED_BARRIER();')
 f.write_text(s);obj.unlink(missing_ok=True)
 sp.run([r/'bin/hipcc','--offload-arch=gfx906','--genco','-fuse-cuid=none','-O3','-ffp-contract=off','-std=c++20','-I.','-Wno-unused-value','-x','hip',f,'-o',fat],check=True)
 sp.run([r/'lib/llvm/bin/clang-offload-bundler','--type=o','--unbundle','--input='+str(fat),'--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--output='+str(obj)],check=True)
 p=sp.run(['python3','tools/vj_strict_gate.py',obj],text=True,stdout=sp.PIPE)
 print(j,[l.split()[1] for l in p.stdout.splitlines() if 'hc_twins' in l], 'PASS' if not p.returncode else 'reject',flush=True)
for v in [f,obj,fat]:v.unlink(missing_ok=True)
