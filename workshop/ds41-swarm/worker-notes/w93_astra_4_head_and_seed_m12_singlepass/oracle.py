# Generate CPU includes directly from the edited HIP. Run from WORK.
from pathlib import Path
import subprocess, os
p=Path('ops/kernels')
h=(p/'vj_ds41_head_batch.hip').read_text().split('static_assert(Cap * Cached')[1]
s=(p/'vj_ds41_verify_compact.hip').read_text().split('void vj_ds41_verify_seed_q8wave12')[1]
def emit(name,text):
    Path('tmp/'+name+'.inc').write_text(text+'\n')
emit('hload',h[h.index('const uint32_t ts'):h.index('__syncthreads();')].rstrip()[:-1])
emit('hdot',h.split('__syncthreads();')[1])
emit('sload',s[s.index('for (uint32_t t = group'):s.index('__syncthreads();')])
emit('sdot',s.split('__syncthreads();')[1].replace('__builtin_nontemporal_load','load'))
d=Path('tmp/base/ops/kernels/vj_ds41_head.hip').read_text()
emit('w4','int32_t w4_xor_dot_corr'+d.split('int32_t w4_xor_dot_corr')[1].split('\n}')[0]+'\n}')
os.environ['TMPDIR']=str(Path('tmp').resolve())
subprocess.run(['clang++','-std=c++20','-O2','-ffp-contract=off','-fno-strict-aliasing','-Itmp/base','-Itmp','oracle.cpp','-o','tmp/oracle'],check=True)
subprocess.run(['tmp/oracle'],check=True)
