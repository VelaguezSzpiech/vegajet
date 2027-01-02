#!/bin/bash
# Offline build: hipcc --genco gfx906 -> unbundle -> strict gate. No GPU access.
# Headers come from the pinned snapshot of repo HEAD adbe687 (the source of the deployed baseline
# 66bf9d4c...), NOT from the live repo working tree, which is being modified concurrently.
set -eu
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
HERE=$(cd "$(dirname "$0")" && pwd)
R=/srv/dev-bulk/vj-ds41-swarm/repo
S=${W70_SRC_ROOT:-$HERE/src_snapshot_adbe687}
SRC=${1:-vj_ds41_raw_wob_mega.hip}; OUT=${2:-vj_ds41_raw_wob_mega.hsaco}
/srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none ${W70_DEFS:-} \
  -I "$S" -I "$S/ops/kernels" -I "$S/include" -o "${OUT%.hsaco}.bundle" "$SRC"
/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input="${OUT%.hsaco}.bundle" --output="$OUT" --unbundle
rm -f "${OUT%.hsaco}.bundle"
/srv/dev/opt/therock-7.12/llvm/bin/llvm-objdump -d --mcpu=gfx906 "$OUT" > "${OUT%.hsaco}.s"
[ -n "${W70_NO_GATE:-}" ] && exit 0
python3 "$R/tools/vj_strict_gate.py" --max-vgpr 40 --gate-bin-dir "$R/build-gpu" --src "$SRC" "$OUT"
python3 "$R/tools/vj_strict_gate.py" --max-vgpr 40 --audit "$OUT" || true
