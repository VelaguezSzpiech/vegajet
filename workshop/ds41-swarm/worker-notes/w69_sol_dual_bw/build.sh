#!/bin/bash
set -euo pipefail
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
mkdir -p work
/srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
  -I /srv/dev-bulk/vj-ds41-swarm/repo vj_ds41_sol_dual.hip -o work/vj_ds41_sol_dual.bundle.o
/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler --type=o \
  --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input work/vj_ds41_sol_dual.bundle.o --output vj_ds41_sol_dual.hsaco --unbundle
python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 \
  --gate-bin-dir /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu vj_ds41_sol_dual.hsaco
python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 \
  --gate-bin-dir /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu --audit vj_ds41_sol_dual.hsaco
/opt/rocm/llvm/bin/llvm-objdump -d --no-show-raw-insn vj_ds41_sol_dual.hsaco > dual.isa
