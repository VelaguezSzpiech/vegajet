#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" MAKEFLAGS=-j2
python3 - <<'PY'
from pathlib import Path
raw = Path('../repo/ops/kernels/vj_ds41_raw_strip.hip').read_text()
src = Path('vj_ds41_sol_csa_woa.hip').read_text()
abi = raw[raw.index('struct alignas(8) WoA'):raw.index('// Four lanes')]
project = src[src.index('void project('):src.index('    r = tb_half_sum(')]
project = project.replace('void project(', 'float project_lane(').replace('        __builtin_amdgcn_sched_barrier(0);\n', '')
Path('project64.inc').write_text('namespace vjraw {\n'+abi+'}\n'+project+'    return r;\n}\n')
PY
nice -n 15 g++ -std=c++20 -O3 -ffp-contract=off -I../repo -I../repo/include -I../repo/ops/kernels parity.cpp -o parity_cpu
nice -n 15 ./parity_cpu
python3 verify.py
# Rebuild the CPU file gate with today's manifest: the prebuilt gate on disk is stale.
python3 - <<'PY'
import re
from pathlib import Path
lines = []
seen = set()
for line in Path('../repo/ops/kernels/hsaco_gates.txt').read_text().splitlines():
    s = line.strip()
    if not s or s.startswith('#'):
        continue
    name, kind, waiver = re.fullmatch(r'([A-Za-z0-9_]+)\s+(stream|tiled)(?:\s+([0-9]+))?', s).groups()
    assert name not in seen
    seen.add(name)
    lines.append(f'{{"{name}", KernelClass::{kind.title()}, {int(waiver or 0)}u}},\n')
Path('hsaco_gates.inc').write_text(''.join(lines))
PY
nice -n 15 g++ -std=c++20 -O2 -pthread -I. -I../repo -I../repo/include \
    ../repo/tools/hsaco_gate_main.cpp ../repo/core/hsaco_gate.cpp ../repo/core/grid_planner.cpp -o w64_file_gate
./w64_file_gate vj_ds41_sol_csa.hsaco vj_ds41_sol_csa_fast.hsaco
git -C ../repo apply --cached --check "$PWD/vm_engine.compact.patch"
printf 'PASS host patch applies to legacy index (check only)\n'
if grep -F 'sp.grid_x = (ds41_verify_env_on("VJ_DS41_SOL_CSA_COMPACT") ? (n + 48u * groups) : (4 * n + 512 * groups)) * 256;' ../repo/core/vm_engine.cpp; then
    printf 'Host worktree already has matching opt-in grid.\n'
fi
sha256sum -c SHA256SUMS
