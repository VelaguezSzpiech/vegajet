#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# hy41_down_rt_build.sh OUT REFMOD   Modules of @downrt (rocm 6.4.1) into OUT and every check they have to pass. Stops at the first failure and leaves no module behind that has not passed. Call through light.sh.
set -euo pipefail; O=$1 REF=$2; mkdir -p "$O"; cd "$(dirname "$0")/.."; export TMPDIR=$O; R=/opt/rocm-6.4.1
for f in 23:iq4xs_p 21:iq3s 18:iq3xxs; do n=vj_hy41_down_rt_${f%:*}; old=vj_hy41_down_rows_${f#*:}
  ROCM_PATH=$R "$R/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -mllvm -structurizecfg-skip-uniform-regions -I. -DVJ_HY_FMT=${f%:*} -DVJ_HY_NAME=$n -x hip ops/kernels/vj_hy41_down_rt.hip -o "$O/last.bundle"
  "$R/llvm/bin/clang-offload-bundler" --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$O/last.bundle" --output="$O/last.o"
  python3 -B tools/hy41_hidden_check.py "$O/last.o"                         # s36..s99 are used behind the compiler's back: never without this
  python3 -B tests/test_hy41_hidden_check.py "$O/last.o" "$O" | tail -1      # and the check itself still finds planted faults
  python3 -B tools/vj_strict_gate.py --max-vgpr 84 "$O/last.o"; python3 -B tools/hy41_hazard_check.py "$O/last.o"; python3 -B tools/hy41_barrier_check.py "$O/last.o"
  python3 -B tools/hy41_fp_check.py "$O/last.o:$n" "$REF/$old.hsaco:$old"
  mv "$O/last.o" "$O/$n.hsaco"
done
(cd "$O"; for f in vj_hy41_down_rt_*.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
echo "hy41_down_rt_build: PASS"
