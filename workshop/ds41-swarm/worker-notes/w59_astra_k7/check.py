from pathlib import Path
import subprocess as sp,re,yaml,os
assert os.environ['VJ_ALLOW_GPU']=='0'
repo=Path('../repo')
base=repo/'build-gpu/hsaco/vj_ds41_raw_k7.hsaco'
def cmd(*args):return sp.check_output(args,text=True)
def abi(path):
 sym=[w[3:6]+w[7:] for l in cmd('readelf','-Ws',path).splitlines() if len(w:=l.split())==8]
 k=yaml.safe_load(cmd('llvm-readobj-18','--notes',path).split('Metadata: ---')[1].split('...')[0])['amdhsa.kernels']
 for x in k:
  assert x['.vgpr_count']<=40 and x['.group_segment_fixed_size']<=13500 and x['.private_segment_fixed_size']==x['.vgpr_spill_count']==x['.sgpr_spill_count']==0
  assert x['.args'][0]['.offset']==0
  del x['.vgpr_count'],x['.sgpr_count']
 return sym,k
orig=abi(base)
for name in ['combined','down','lean']:
 p=Path(name+'.hsaco');assert abi(p)==orig
 size=int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)',cmd('readelf','-SW',p))[1],16)
 assert size<=20480
 isa=cmd('/srv/dev/opt/therock-7.12/llvm/bin/llvm-objdump','-d',p)
 assert not re.search(r'\b(flat_load\w*|v_mul_lo_u32|s_bfe_i64|scratch_\w+)\b',isa)
 print(name,'ABI, symbol names/types, ISA OK; .text',size,flush=True)
 sp.run(['python3',repo/'tools/vj_strict_gate.py','--max-vgpr','40','--gate-bin-dir',repo/'build-gpu','--abi-header',repo/'ops/kernels/vj_ds41_k7_v3.hpp','--src',repo/'ops/kernels/vj_ds41_k7_moe.hip','--src',name+'.hip',p],check=True)
# Compile the actual lane functions on CPU with byte-wise loads and emulated sdot4.
k=repo/'ops/kernels'
moe=(k/'vj_ds41_k7_moe.hip').read_text();v3=(k/'vj_ds41_k7_v3.hip').read_text();raw=(k/'vj_ds41_raw_k7.hiph').read_text()
s=Path('combined.hip').read_text();lean=Path('lean.hip').read_text()
def part(t,a,b):return t[t.index(a):t.index(b,t.index(a))]
def math(t):return re.sub(r'asm volatile\(.*?\);',';',t,flags=re.S)
assert part(lean,'struct LdsQ8','DEV void stage_gu')==part(s,'struct LdsQ8','DEV void stage_gu')
assert part(Path('down.hip').read_text(),'DEV float row_dot','DEV void down_slot')==part(s,'DEV float row_dot','DEV void down_slot')
code=part(moe,'VJ_K7_DEV int32_t dot_q3(', 'VJ_K7_DEV float sum8').replace('VJ_K7_DEV','inline')
code+=part(s,'struct LdsQ8','// SPDX-License')
code+='namespace ref {\n'+part(raw,'using Reg4','DEV void stage_gu').replace('consume<W4>','ref::consume<W4>')+part(v3,'template <bool W4, uint32_t Step','template <bool W4>\nDEV void gu_rows')+'}\n'
code+=part(s,'using Reg4','DEV void stage_gu')+part(s,'template<bool W4>\nDEV float row_dot','template <bool W4>\nDEV void down_slot')+part(lean,'template<bool W4>\nDEV Pair duo','template <bool W4>\nDEV void down_slot')
code+='template<class A,class SM> void stage(A a,SM &sm,unsigned tid,unsigned nblk){\n'+part(s,'    auto* pack = reinterpret_cast<uint4*>(sm.pack);','    __syncthreads();')+'}\n'
Path('cpu.inc').write_text(math(code))
sp.run(['clang++','-std=c++20','-ffp-contract=off','-fno-strict-aliasing','-O2','-I../repo','cpu.cpp','-o','cpu'],check=True)
sp.run(['./cpu'],check=True)
