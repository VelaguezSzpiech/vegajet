#!/usr/bin/env python3
import hashlib, json, os, re, subprocess, sys
from pathlib import Path
os.environ.update(VJ_ALLOW_GPU='0', TMPDIR=os.getcwd(), PYTHONDONTWRITEBYTECODE='1')
root = Path(__file__).resolve().parent
os.chdir(root)
repo = Path('/srv/dev-bulk/vj-ds41-swarm/repo')
obj = root / 'vj_ds41_sol_dual.hsaco'
src = root / 'vj_ds41_sol_dual.hip'
# 1) Strict gate exact + audit
g = subprocess.run(['python3', str(repo/'tools/vj_strict_gate.py'), '--max-vgpr', '40',
                    '--gate-bin-dir', str(repo/'build-gpu'), str(obj)], text=True, capture_output=True)
print(g.stdout.strip()); print(g.stderr.strip(), file=sys.stderr)
assert g.returncode == 0 and 'PASS(<=40 6-wave)' in g.stdout
a = subprocess.run(['python3', str(repo/'tools/vj_strict_gate.py'), '--max-vgpr', '40',
                    '--gate-bin-dir', str(repo/'build-gpu'), '--audit', str(obj)], text=True, capture_output=True)
print(a.stdout.strip())
assert a.returncode == 0
# 2) ELF metadata / ABI
llvm = '/opt/rocm/llvm/bin/llvm-'
notes = subprocess.check_output([llvm+'readelf', '--notes', str(obj)], text=True)
syms = subprocess.check_output([llvm+'readelf', '--symbols', str(obj)], text=True)
for field, value in [('offset', 0), ('size', 160), ('value_kind', 'by_value'),
                     ('kernarg_segment_size', 160), ('wavefront_size', 64),
                     ('max_flat_workgroup_size', 512), ('sgpr_spill_count', 0),
                     ('vgpr_spill_count', 0), ('private_segment_fixed_size', 0)]:
    assert re.search(r'\.'+field+r':\s+'+str(value)+r'\b', notes), (field, value)
assert '.name:           vj_ds41_sol_dual' in notes
assert re.search(r'FUNC\s+GLOBAL\s+PROTECTED.*\svj_ds41_sol_dual$', syms, re.M)
vgpr = int(re.search(r'\.vgpr_count:\s+(\d+)', notes)[1])
lds = int(re.search(r'\.group_segment_fixed_size:\s+(\d+)', notes)[1])
assert vgpr <= 40 and lds <= 8192, (vgpr, lds)
# 3) ISA checks
isa = subprocess.check_output([llvm+'objdump', '-d', '--no-show-raw-insn', str(obj)], text=True)
assert 'v_mul_lo_u32' not in isa and 's_bfe_i64' not in isa and 'flat_load' not in isa and 'flat_store' not in isa
assert 'buffer_load_dwordx4' in isa and 's_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)' in isa
# 4) source hygiene: no banned inline asm loads/waits
text = src.read_text()
assert not re.search(r'asm\s*(?:volatile)?\s*\([^;]*buffer_load_', text)
assert not re.search(r'asm\s*(?:volatile)?\s*\([^;]*global_load_', text)
assert not re.search(r's_waitcnt\s+vmcnt\(\s*[1-9]', text)
print(f'ELF PASS: symbol vj_ds41_sol_dual, VGPR {vgpr}, LDS {lds} B, 160 B by-value kernarg, wave64, max WG 512')
# 5) CPU parity
if not (root/'oracle').exists():
    subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fno-strict-aliasing',
                    f'-I{repo}', f'-I{repo}/ops/kernels','oracle.cpp','-o','oracle'], check=True)
o = subprocess.run(['./oracle'], text=True, capture_output=True)
print(o.stdout.strip()); assert o.returncode == 0 and o.stdout.startswith('PASS:')
print('ALL VERIFY CHECKS PASSED')
