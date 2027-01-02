#!/usr/bin/env python3
import pathlib, re, subprocess, sys
P = pathlib.Path
repo = P('../repo')
abi = repo/'ops/kernels/vj_ds41_verify_pmc.abi'
sizes = dict(x.split('=') for x in abi.read_text().splitlines())
objects = sorted(P('candidate').glob('*.hsaco'))
assert len(objects) == 5
subprocess.run([sys.executable,'-B',repo/'tools/vj_strict_gate.py','--max-vgpr','40','--max-lds','16384','--gate-bin-dir',repo/'build-gpu','--kernarg-map',abi,*objects],check=True)
for obj in objects:
    elf = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-n','-S',obj],text=True)
    isa = subprocess.check_output(['/srv/dev/opt/therock-7.12/llvm/bin/llvm-objdump','-d','--mcpu=gfx906',obj],text=True)
    assert 's_bfe_i64' not in isa and 'scratch_' not in isa
    text = int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)',elf)[1],16)
    assert text < 24576
    assert 'gfx906' in elf
    fields = lambda s: list(map(int,re.findall(r'\.'+s+r':\s+(\d+)',elf)))
    kernels = re.findall(r'\.name:\s+(vj_verify_\w+)',elf)
    assert kernels and kernels == re.findall(r'\.name:\s+(vj_verify_\w+)',obj.with_suffix('.elf').read_text())
    offsets = re.findall(r'\.offset:\s+(\d+)\s+\.size:\s+4\s+\.value_kind:\s+hidden_block_count_x',elf)
    assert offsets == [sizes[k] for k in kernels]
    for field,ceiling in [('vgpr_count',40),('vgpr_spill_count',0),('sgpr_spill_count',0),('private_segment_fixed_size',0),('group_segment_fixed_size',16384)]:
        data = fields(field)
        assert len(data) == len(kernels) and max(data) <= ceiling
    def counts(s):
        return [s.count(i) for i in ['buffer_load_dwordx4','ds_write_b128','v_dot4_i32_i8']]
    orig = (P('baseline')/obj.with_suffix('.isa').name).read_text()
    print(obj.stem, 'PASS explicit',offsets,'text',text,'static x4,ds_write128,dot4',counts(orig),'->',counts(isa))
