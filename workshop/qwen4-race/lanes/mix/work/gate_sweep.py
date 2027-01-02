# Sweep scheduler boundaries before testing expensive SIMT variants.
from pathlib import Path
import subprocess as sp, os
root=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/mix');r=Path('/srv/dev/opt/therock-7.12');os.environ.update(TMPDIR=str(root/'tmp'),VEGAJET_ROCM_PATH=str(r))
os.chdir(Path(__file__).parent.parent/'src')
src=Path('ops/kernels/q4/vj_q4_mix.hip').read_text();f=root/'try.hip';obj=root/'try.co';fat=root/'try.hsaco'
for j in range(16,20):
 s=src
 if j&1:s=s.replace('    group.template operator()<8>(0);\n    if constexpr(N==10) group.template operator()<2>(8);','    if constexpr(N==10) group.template operator()<2>(8);\n    group.template operator()<8>(0);')
 if j&2:s=s.replace('const int32_t sum=dot16_q8_i32(w0,x[off+i][g])+dot16_q8_i32(w1,x[off+i][8+g]);','const int32_t z=dot16_q8_i32(w0,x[off+i][g]); Q4_SCHED_BARRIER(); const int32_t sum=z+dot16_q8_i32(w1,x[off+i][8+g]);')
 if j&1:s=s.replace('        const uint32_t m=first+u;', '        Q4_SCHED_BARRIER();\n        const uint32_t m=first+u;')
 if j&2:s=s.replace('const float q0=sigmoid_dev(dot[0]);','const float q0=Split ? sigmoid_dev(dot[0]) : dot[0];').replace('scratch[r][s][pos]=q0;', 'scratch[r][s][pos]=sigmoid_dev(q0);')
 if j&4:s=s.replace('    const uint32_t col=start+j, b=(s*2048u+(col<2048u ? col : 0u))*8u+g;', '    const uint32_t col=start+j, b=(s*2048u+(!Split || col<2048u ? col : 0u))*8u+g;')
 f.write_text(s)
 sp.run([r/'bin/hipcc','--offload-arch=gfx906','--genco','-fuse-cuid=none','-O3','-ffp-contract=off','-std=c++20','-I.','-Wno-unused-value','-x','hip',f,'-o',fat],check=True)
 obj.unlink(missing_ok=True)
 sp.run([r/'lib/llvm/bin/clang-offload-bundler','--type=o','--unbundle','--input='+str(fat),'--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--output='+str(obj)],check=True)
 p=sp.run(['python3','tools/vj_strict_gate.py',obj],text=True,stdout=sp.PIPE)
 print(j,[(a.split()[0],a.split()[1],a.split()[-1]) for a in p.stdout.splitlines() if 'mix_late' in a],flush=True)
for v in [f,obj,fat]:v.unlink(missing_ok=True)
