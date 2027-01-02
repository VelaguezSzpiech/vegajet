#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# From repo root, inside light.sh. Build vj_hsaco_gate first (CPU_ONLY).
set -euo pipefail
D=$HY_BUILDS/astra3; R=$VEGAJET_ROCM_PATH; O=$D/va3t2; export TMPDIR=$D OPENBLAS_NUM_THREADS=1
mkdir -p "$O/mod"
old=vj_hy41_down_rows_iq4xs_p; new=${old}_va3t2; m=$O/mod/vj_hy41_va3t2_down_rows_iq4xs_p.hsaco
python3 -B tools/hy41_climb_tail.py 2 "$O/t2.hip"
"$R/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -DVJ_HY_FMT=23 -DVJ_HY_NAME=$new -DVJ_DR_PAIRS=2 -DVJ_DR_DECODE=8 -DVJ_DR_VGPR=64 -x hip "$O/t2.hip" -o "$O/t2.bundle"
"$R/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$O/t2.bundle" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$m"
"$D/cmake/vj_hsaco_gate" "$m"
python3 -B tools/hy41_hazard_check.py "$m"
python3 -B tools/hy41_barrier_check.py "$m"
python3 -B tools/hy41_fp_check.py "$m:$new" "$HY_BUILDS/split9/engg/mod/$old.hsaco:$old"
python3 -B tools/hy41_climb_bounds.py
for order in 0123 3210; do
 ROW_ORDER=$order python3 -B tools/hy41_climb_down.py va3t2 23
 ROW_ORDER=$order python3 -B tools/hy41_climb_score.py va3t2
done
cd "$O/mod"; f=${m##*/}; echo "$(sha256sum "$f" | cut -d' ' -f1) $(stat -c %s "$f") $f" > SHA256SUMS
