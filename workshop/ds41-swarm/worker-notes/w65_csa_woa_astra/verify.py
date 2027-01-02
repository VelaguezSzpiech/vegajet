#!/usr/bin/env python3
# Offline ELF checks; compare layouts against the two existing dispatch ABIs.
import re, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path('../repo/tools').resolve()))
from vj_strict_gate import parse_amdhsa_notes, scan_disasm, audit_hsaco

path = 'vj_ds41_csa_woa_split.hsaco'
spec = {'vj_ds41_csa_pack1wg': ('sol_csa', 'sol_csa', 128),
        'vj_ds41_woa_q8_stream': ('raw_strip', 'raw_woa', 48)}
elf = subprocess.check_output(['readelf', '-SW', path], text=True)
size = int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)', elf)[1], 16)
assert 0 < size <= 16384
print('.text', size, 'bytes')
notes = {k['name']: k for k in parse_amdhsa_notes(path)}
assert notes.keys() == spec.keys()
ds, audit = scan_disasm(path), audit_hsaco(path)
def layout(k):
    return [(v['offset'], v['size'], v['value_kind']) for v in k['args']]
for name, (obj, sym, n) in spec.items():
    base = parse_amdhsa_notes(f'../repo/build-gpu/hsaco/vj_ds41_{obj}.hsaco')
    old = next(k for k in base if k['name'] == 'vj_ds41_'+sym)
    k, d, a = notes[name], ds[name], audit[name]
    assert layout(k) == layout(old)
    assert k['kernarg_segment_size'] == old['kernarg_segment_size'] == n+256
    assert [v['offset'] for v in k['args'] if v['value_kind']=='hidden_block_count_x'] == [n]
    assert k['wavefront']==64 and 0 < k['vgpr'] <= 40
    assert not any(k[x] for x in ('scratch','vgpr_spill','sgpr_spill'))
    assert not any(d[x] for x in ('atomics','flat','mul_u32','s_bfe_i64','bad_decode','deny'))
    assert d['endpgm'] and d['barriers']
    assert not any(a[x] for x in ('terminal_hazards','load_use_hazard_details','barrier_hazards'))
    if n==48: assert a['x4_per_wait'] >= 1.5
    print('PASS', name, 'ABI', n, 'VGPR', k['vgpr'], 'x4/wait', a['x4_per_wait'], 'no spills/atomics/hazards')
