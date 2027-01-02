#!/bin/bash
set -euo pipefail
B=/srv/dev-bulk/builds/hy41/kexp
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 HY41_BASE=$B/hs/base/vj_kfd_base.hsaco
export PATH=/opt/rocm/llvm/bin:$PATH
[[ $(grep -c 'relL2 .* ok' pairreal.log) == 8 ]]
grep -E 'real:|relL2|native|planes' pairreal.log
[[ $(grep -c ': 0 of .* weights differ' layout5.log) == 10 ]]
for a in c1 ro1 p1 rop1 base; do (cd "$B/hs/$a"; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -); done
(cd ../src; tools/vj_strict_gate.py --max-vgpr 48 --src ops/kernels/vj_hy41_exp_row1.hip "$B"/hs/{c1,ro1,p1,rop1}/{gu,down}{21,23}.hsaco)
python3 -I - <<'PY'
from pathlib import Path
b=Path('/srv/dev-bulk/builds/hy41/kexp'); e=b/'bin/probe8'; g=Path('../src/ops/kernels/hsaco_gates.txt'); blob=e.read_bytes();assert e.stat().st_mtime>g.stat().st_mtime and (b/'core/generated/hsaco_gates.inc').stat().st_mtime>g.stat().st_mtime
assert all(line.split()[0].encode() in blob for line in g.read_text().splitlines() if line.startswith('vj_hy41'))
print('PASS: binary includes all lane gate entries')
PY
"$B/bin/probe8" --pair-cpu "$B/hs"
