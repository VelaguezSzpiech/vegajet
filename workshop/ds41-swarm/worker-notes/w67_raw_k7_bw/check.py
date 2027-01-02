#!/usr/bin/env python3
# Offline ELF checks and CPU extraction, adapted from W59.
import os, re, subprocess as sp, json, yaml
from pathlib import Path
os.environ.update(VJ_ALLOW_GPU='0', TMPDIR=os.getcwd(), PYTHONDONTWRITEBYTECODE='1')
repo=Path('../repo')
k=repo/'ops/kernels'
obj=Path('vj_ds41_raw_k7.hsaco')
base=repo/'build-gpu/hsaco'/obj

def cmd(*args): return sp.check_output(args,text=True)
def abi(path):
    symbols=[w[3:6]+w[7:] for l in cmd('readelf','-Ws',path).splitlines() if len(w:=l.split())==8]
    kernels=yaml.safe_load(cmd('llvm-readobj-18','--notes',path).split('Metadata: ---')[1].split('...')[0])['amdhsa.kernels']
    for x in kernels:
        assert x['.vgpr_count']<=40 and x['.private_segment_fixed_size']==x['.vgpr_spill_count']==x['.sgpr_spill_count']==0
        assert x['.args'][0]['.offset']==0
        del x['.vgpr_count'],x['.sgpr_count']
    return symbols,kernels
assert abi(obj)==abi(base)
g=json.loads(Path('gate.json').read_text())
assert g['ok'] and len(g['kernels'])==3
for x in g['kernels']:
    assert 0<x['text']<=16384 and x['hazards']==x['mul_u32']==x['scratch']==0
    gu=x['name'].endswith('_gu')
    assert x['x4_per_wait'] >= (2 if gu else 1.5) and (not gu or x['lds']<=8192)
isa=cmd('/srv/dev/opt/therock-7.12/llvm/bin/llvm-objdump','-d',obj)
assert not re.search(r'\b(flat_load\w*|v_mul_lo_u32|s_bfe_i64|scratch_\w+)\b',isa)
sp.run(['python3',repo/'tools/vj_strict_gate.py','--max-vgpr','40','--gate-bin-dir',repo/'build-gpu','--abi-header',k/'vj_ds41_k7_v3.hpp','--src',k/'vj_ds41_k7_moe.hip','--src',obj.with_suffix('.hip'),obj],check=True)
print('PASS: symbols, AMDHSA ABI, ISA, budgets',flush=True)
moe=(k/'vj_ds41_k7_moe.hip').read_text();v3=(k/'vj_ds41_k7_v3.hip').read_text();raw=(k/'vj_ds41_raw_k7.hiph').read_text()
s=obj.with_suffix('.hip').read_text()
def part(t,a,b):return t[t.index(a):t.index(b,t.index(a))]
# X prefetch changes only which register supplies the original 16-byte vector.
assert part(s,'        float m = fmaxf','\n}\n\ntemplate <bool W4>')==raw[raw.index('        float m = fmaxf'):].rstrip()[:-2]
assert part(s,'DEV void hc_post','template<bool W4>')==part(v3,'DEV void hc_post','template <bool W4>')
assert part(s,'// No grid wait','\n}\n#undef DEV')==part(v3,'// No grid wait','\n}\n#undef DEV').replace('#endif\n','')
code=part(moe,'VJ_K7_DEV int32_t dot_q3(', 'VJ_K7_DEV float sum8').replace('VJ_K7_DEV','inline')
code+=part(s,'struct LdsQ8','// SPDX-License')
code+='namespace ref {\n'+part(raw,'using Reg4','DEV void stage_gu').replace('consume<W4>','ref::consume<W4>')+part(v3,'template <bool W4, uint32_t Step','template <bool W4>\nDEV void gu_rows')+'}\n'
code+=part(s,'using Reg4','DEV void stage_gu')+part(s,'template<bool W4>\nDEV Pair duo','template <bool W4>\nDEV void down_slot')
code+='template<bool ComputeOnly=false,class A,class SM> void stage(A a,SM &sm,unsigned tid,unsigned nblk){\n'+part(s,'    auto* pack = reinterpret_cast<uint4*>(sm.pack);','    __syncthreads();')+'}\n'
Path('cpu.inc').write_text(re.sub(r'asm volatile\(.*?\);','{}',code,flags=re.S))
sp.run(['nice','-n','15','clang++','-std=c++20','-ffp-contract=off','-fno-strict-aliasing','-O2','-I../repo','oracle.cpp','-o','oracle'],check=True)
sp.run(['./oracle'],check=True)
