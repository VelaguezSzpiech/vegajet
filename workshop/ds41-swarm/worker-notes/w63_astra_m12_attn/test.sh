#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
python3 macro_cpu.py
python3 - <<'PY'
from pathlib import Path
s=Path('../repo/ops/kernels/vj_ds41_verify_m.hip').read_text()
Path('emu_math.inc').write_text(s[s.index('VJ_V_DEV int32_t dot_q4_bias_lo'):s.index('// Exact 32-lane reduction')]+s[s.index('VJ_V_DEV float sum8('):s.index('VJ_V_DEV float max32(')])
PY
for b in woa_cpu macro_cpu; do
 (flock 9; flock 8; flock 7; nice -n15 g++ -O2 -std=c++17 -ffp-contract=off -pthread -I../repo -I../repo/include -I../repo/ops/kernels -I../repo/agent/MODEL_TEMPLATE "$b.cpp" -o "$b") 9<../locks/compile_slot0.lock 8<../locks/compile_0.lock 7<../compile_0.lock 2>"$b.compile.log" || { head -40 "$b.compile.log"; exit 1; }
 nice -n15 ./"$b"
done
