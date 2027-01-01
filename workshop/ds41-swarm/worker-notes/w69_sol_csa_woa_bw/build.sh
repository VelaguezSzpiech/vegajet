#!/usr/bin/env bash
# Reproducible offline build + strict gate for w69 SOL CSA / WoA candidate.
set -euo pipefail
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
REPO=/srv/dev-bulk/vj-ds41-swarm/repo
HIPCC=/srv/dev/opt/therock-7.12/bin/hipcc
BUNDLER=/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler
[ -x "$BUNDLER" ] || BUNDLER=/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler
# Stage a complete ops/kernels copy so the repo stays read-only; overlay modified sources.
rm -rf work/kernels
cp -a "$REPO/ops/kernels" work/kernels
cp vj_ds41_sol_csa.hip vj_ds41_raw_strip.hip vj_ds41_sol_csa_woa.hip work/kernels/
mkdir -p work/final
nice -n 15 "$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
    -I "$REPO" -o work/final/vj_ds41_sol_csa.bundle work/kernels/vj_ds41_sol_csa.hip
nice -n 15 "$BUNDLER" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input=work/final/vj_ds41_sol_csa.bundle --output=vj_ds41_sol_csa.hsaco --unbundle
python3 "$REPO/tools/vj_strict_gate.py" --max-vgpr 40 \
    --gate-bin-dir "$REPO/build-gpu" vj_ds41_sol_csa.hsaco | tee gate.log
python3 "$REPO/tools/vj_strict_gate.py" --max-vgpr 40 --audit \
    vj_ds41_sol_csa.hsaco | tee audit.log
