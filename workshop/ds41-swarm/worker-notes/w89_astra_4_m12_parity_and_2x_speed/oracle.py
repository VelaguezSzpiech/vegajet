#!/usr/bin/env python3
# Offline CPU verification. GU shim adapted from W63 check.cpp; emulate production bodies, not translated math.
import os,re,subprocess as sp
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(VJ_ALLOW_GPU='0', TMPDIR=str(Path('tmp').resolve()))
r=Path('../repo'); k=r/'ops/kernels'; lane=Path('ops/kernels')
def build(src,out,compiler='clang++',flags=()):
    sp.run(['nice','-n','15',compiler,'-std=c++20','-O2','-ffp-contract=off','-I.','-I../repo','-I../repo/include','-I../repo/ops/kernels',*flags,src,'-o',out],check=True)
build('tests/test_ds41_verify_m12_cpu.cpp','dense_test')
sp.run(['./dense_test'],check=True)
build('oracle_woa_lds.cpp','woa_test')
sp.run(['./woa_test'],check=True)
helpers=(k/'vj_ds41_verify_m.hip').read_text()
header=helpers[helpers.index('VJ_V_DEV int32_t dot_q3_lo'):helpers.index('// Exact 32-lane reduction order')]
for which in ['live','lane']:
    if which=='live': s=Path('../w63_astra_gu12_v2/rank6.hip').read_text()
    else: s=(lane/'vj_ds41_verify_gu_m12_compact.hip').read_text().replace('#include "vj_ds41_verify_pmc_gu12.hiph"',(lane/'vj_ds41_verify_pmc_gu12.hiph').read_text())
    body=s[s.index('struct Tile'):s.index('} // namespace vjburst')]
    body=re.sub(r'asm volatile\(.*?;', '',body,flags=re.S).replace('__attribute__((address_space(4)))','')
    body=body.replace('        const unsigned output = tid_now()', '        if(!threadIdx.x) capture(x,own);\n        const unsigned output = tid_now()')
    Path('cpu.inc').write_text(header+body)
    build('gu_oracle.cpp','gu_test','g++')
    print(which,flush=True)
    sp.run(['./gu_test'],check=True)
    assert sp.run(['./gu_test','corrupt']).returncode==42
    print('GU corruption caught',flush=True)
# Reuse only the standalone numerical part of the production thread emulator.
s=(r/'tests/test_ds41_verify_batch_attn.cpp').read_text().split('namespace vegajet::vmengine {')[0]
s='#include "core/ds41_verify_rows.hpp"\n'+s[s.index('#include "tests/ds41_olora'):]
s=s.replace('    const float sink[3]', '''    // Cross-check identity against real scalar TopK, not an assumed ordering.
    float scores[512]{};
    for (unsigned j=0;j<512;++j) scores[j]=sample(j+543);
    for (unsigned m=0;m<M;++m) {
        int32_t ids[512];
        vj_ds41_cpu_idx_select_fast(scores,ids,nullptr,(pos0+m+1)/2,0,8,2048);
        CHECK(!memcmp(ids,sel.data()+m*512,sizeof ids));
    }
    const float sink[3]''')
s=s.replace('        std::fill(sel.begin(), sel.end(), -1234567);','        std::fill(sel.begin(), sel.end(), 0);',1)
s=s.replace('        CHECK(out == expected);\n        sel = saved_sel;', '''        unsigned bad=0;
        for (unsigned j=0;j<out.size();++j) bad+=out[j]!=expected[j];
        printf("pos=%u M=%u zero sel vs scalar mismatches=%u/%zu\\n",pos0,M,bad,out.size());
#ifdef HISTORICAL
        CHECK(bad && memcmp(out.data()+2*row_words,expected.data()+2*row_words,4*row_words));
#else
        CHECK(!bad);
#endif
        sel = saved_sel;''')
s+='\nint main(){for(unsigned m:{6u,12u}) numerical(128,m,true,4,false);}\n'
old=sp.check_output(['git','-C','../repo','show','6213e41^:ops/kernels/vj_ds41_verify_csa_attn_m.hiph'])
Path('tmp/ops/kernels').mkdir(parents=True,exist_ok=True)
Path('tmp/ops/kernels/vj_ds41_verify_csa_attn_m.hiph').write_bytes(old)
for name,flags in [('current',[]),('historical',['-DHISTORICAL','-Itmp'])]:
    # Put the historical header first without changing the repo include roots.
    print(name,flush=True)
    Path('tmp/csa.cpp').write_text(s.replace('"ops/kernels/vj_ds41_verify_csa_attn_m.hiph"','"../repo/ops/kernels/vj_ds41_verify_csa_attn_m.hiph"') if name=='current' else s)
    build('tmp/csa.cpp','csa_test',flags=['-pthread',*flags])
    sp.run(['./csa_test'],check=True)
