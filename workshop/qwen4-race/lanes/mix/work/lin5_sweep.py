# Build temporary experimental source from lane prototypes. Never touches the runtime tree.
from pathlib import Path
import subprocess as sp,os,re
w=Path(__file__).resolve().parent
os.chdir(w.parent/'src')
o=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/mix');r=Path('/srv/dev/opt/therock-7.12');os.environ.update(TMPDIR=str(o/'tmp'),VEGAJET_ROCM_PATH=str(r),SIM_WORKERS='3',SIM_MEM_GB='6')
base=(w/'r5-lin.hip').read_text(); helper=(w/'r3-dense.hip').read_text(); helper=helper[helper.index('template<bool High>'):helper.index('template<uint32_t Waves,bool Full>')]
base='#include "ops/kernels/q4/q4_dev.hiph"\nusing namespace vegajet::q4;\n'+helper+base[base.index('// Linear sibling projections:'):]
h=o/'lin5/ops/kernels/q4/vj_q4_mix.hip';h.parent.mkdir(exist_ok=True,parents=True)
obj=o/'lin5.co';fat=o/'lin5.hsaco'; flags=[str(r/'bin/hipcc'),'--offload-arch=gfx906','-fuse-cuid=none','-O3','-ffp-contract=off','-std=c++20','-I'+str(o/'lin5'),'-I.','-Wno-unused-value','-x','hip']
choices=[]
for j in range(1,8):
 s=base
 if j&1:
  s=re.sub(r'^ +const float f=f16_bits_to_f32.*$', '',s,flags=re.M)
  for p,b in [('f','sa'),('g','sb')]:s=s.replace(f'fmaf({p}*s[i],',f'fmaf(side?mix_scale<true>({b},s[i]):mix_scale<false>({b},s[i]),')
 if j&2:
  start='            z[0]+=vjred::lane_xor<16>(z[0]); z[0]+=vjred::lane_xor<32>(z[0]);'
  s=s.replace(start, '#ifdef Q4_EMU\n'+start+'\n#else\n            z[0]+=__builtin_bit_cast(float,__builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int,z[0]),0x401F));\n            z[0]+=__builtin_bit_cast(float,__builtin_amdgcn_ds_bpermute(int((l^32)*4),__builtin_bit_cast(int,z[0])));\n#endif')
 if j&4:s=s.replace('                    Q4_SCHED_BARRIER();\n#pragma unroll','\n#pragma unroll')
 h.write_text(s);obj.unlink(missing_ok=True)
 sp.run(flags+['--genco',h,'-o',fat],check=True)
 sp.run([r/'lib/llvm/bin/clang-offload-bundler','--type=o','--unbundle','--input='+str(fat),'--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--output='+str(obj)],check=True)
 g=sp.run(['python3','tools/vj_strict_gate.py',obj],text=True,stdout=sp.PIPE)
 vr=[int(l.split()[1]) for l in g.stdout.splitlines() if 'vj_q4_mix_lin' in l]
 print(j,vr, 'PASS' if not g.returncode else 'reject',flush=True)
 if not g.returncode:choices.append((max(vr),sum(vr),j,s))
_,_,j,s=min(choices);print('selected',j,flush=True);h.write_text(s);(w/'lin5-best.hip').write_text(s)
sp.run(['g++','-O2','-DQ4_EMU','-I'+str(o/'lin5'),'-I.','-ffp-contract=off','-std=c++20',w/'r5-lin.cpp','-o',o/'lin5_check'],check=True)
sp.run([o/'lin5_check'],check=True)
sp.run(flags+[w/'r5-lin.cpp','-o',o/'lin5_probe','-Wl,-rpath,'+str(r/'lib')],check=True)
for m in ['30','16']:sp.run(['/srv/dev/projects/irongate/sim/forecast',o/'lin5_probe',m],check=True)
