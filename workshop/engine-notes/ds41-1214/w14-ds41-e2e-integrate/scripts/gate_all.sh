#!/usr/bin/env bash
# Offline: hipcc --offload-arch=gfx906 compile only (no GPU), then vj_hsaco_gate + vj_isa_scan + independent objdump grep + table.
set -euo pipefail
TOOL=${1:-therock}   # therock = /srv/dev/opt/therock-7.12 (project reference toolchain), rocm641 = /opt/rocm (6.4.1)
W=$(cd "$(dirname "$0")/.." && pwd); S=$W/src; H=$W/hsaco-$TOOL; T=$W/build-cpu
if [ "$TOOL" = therock ]; then R=/srv/dev/opt/therock-7.12; LLVM=$R/lib/llvm/bin; else R=/opt/rocm; LLVM=/opt/rocm/lib/llvm/bin; fi
mkdir -p $H
KS="vj_router_sqrtsoftplus_topp vj_mla_olora_sliding_delta vj_dspark_markov_draft vj_verify_tropical_argmax_tp3 vj_prefill_moe_grouped_dot8 vj_moe_bucket_sort vj_subwave_dot8_k768 vj_moe_dot8 vj_moe_weight_major"
cd $S
for k in $KS; do
  (nice -n 10 $R/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I . -Wno-pragma-once-outside-header -o $H/$k.bundle ops/kernels/$k.hip >$H/$k.cc.log 2>&1 \
   && $LLVM/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$H/$k.bundle --output=$H/$k.hsaco --unbundle \
   && $LLVM/llvm-objdump -d --mcpu=gfx906 $H/$k.hsaco > $H/$k.s) &
done; wait
python3 -I $W/scripts/gate_table.py $H $T "$KS" | tee $W/HSACO_GATE_TABLE.$TOOL.md
