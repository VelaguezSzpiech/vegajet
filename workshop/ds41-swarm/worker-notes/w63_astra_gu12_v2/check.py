#!/usr/bin/env python3
import os,sys,re,subprocess as sp
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(VJ_ALLOW_GPU='0', TMPDIR=os.getcwd())
sys.dont_write_bytecode=True
sys.path.insert(0,'../repo/tools')
import vj_strict_gate as gate
ref='../repo/build-gpu/hsaco/vj_ds41_verify_pmc_gu12.hsaco'
def abi(file):
    z=gate.parse_amdhsa_notes(file)
    assert len(z)==2 and {k['name'] for k in z}=={'vj_verify_pmc_prep12','vj_verify_pmc_gu12'}
    for k in z:
        assert not gate.check_kernarg_abi(k,192)
        assert k['args'][0]['size']==192 and k['args'][1]['offset']==192 and k['kernarg_segment_size']==448
        if file!=ref:
            assert not (k['scratch'] or k['vgpr_spill'] or k['sgpr_spill']) and k['vgpr']<=40 and k['lds']<=16384
    return [(k['name'],k['args'],k['kernarg_segment_size'],k['wavefront']) for k in z]
helpers=Path('../repo/ops/kernels/vj_ds41_verify_m.hip').read_text()
def validate(n):
    isa=Path(n+'.isa').read_text()
    assert not re.search(r'\b(v_mul_lo_u32|s_bfe_i64|flat_\w+)',isa)
    sec=sp.check_output(['readelf','-SW',n+'.hsaco'],text=True)
    assert int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)',sec)[1],16)<24576
    assert abi(n+'.hsaco')==abi(ref)
    print(n, 'ABI matches; hidden block 192, segment 448', flush=True)
for n in sys.argv[1:] or ('baseline','rank6','paired','duo'):
    if n=='baseline':
        print(n,flush=True)
        k=Path('../repo/ops/kernels')
        s=(k/'vj_ds41_verify_gu_m12_compact.hip').read_text().replace('#include "vj_ds41_verify_pmc_gu12.hiph"',(k/'vj_ds41_verify_pmc_gu12.hiph').read_text())
    else:
        validate(n)
        s=Path(n+'.hip').read_text()
    body=s[s.index('struct Tile'):s.index('} // namespace vjburst')]
    body=re.sub(r'asm volatile\(.*?;', '',body,flags=re.S).replace('__attribute__((address_space(4)))','')
    body=body.replace('        const unsigned output = tid_now()', '        if(!threadIdx.x) capture(x,own);\n        const unsigned output = tid_now()')
    header=helpers[helpers.index('VJ_V_DEV int32_t dot_q3_lo'):helpers.index('// Exact 32-lane reduction order')]
    Path('cpu.inc').write_text(header+body)
    sp.run(['nice','-n','15','g++','-O2','-std=c++20','-ffp-contract=off','-I../repo','-I../repo/include','check.cpp','-o','check'],check=True)
    sp.run(['./check'],check=True)
    neg=sp.run(['./check','corrupt'],capture_output=True,text=True)
    assert neg.returncode==42 and 'FP mismatch' in neg.stdout
    print('PASS negative control: corruption detected',flush=True)
