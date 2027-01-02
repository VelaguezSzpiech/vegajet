#!/usr/bin/env bash
# build_one.sh NAME SRC_REL FLAGS...  -> hsaco/NAME.hsaco + logs/strict_gate_NAME.log (lane gate manifest)
set -euo pipefail
W=/srv/dev-bulk/vj-ds41-swarm/w87_astra_4_tree_top2_prose
ROOT=$W/lane
NAME=$1; SRC=$2; shift 2
HIPCC=/srv/dev-bulk/vj-ds41-swarm/bin/hipcc
BUND=/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler
OUT=$W/hsaco/$NAME.hsaco
$HIPCC --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$ROOT" "$@" -o $W/hsaco/$NAME.bundle "$ROOT/$SRC"
$BUND --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$W/hsaco/$NAME.bundle --output=$OUT --unbundle
rm -f $W/hsaco/$NAME.bundle
K=$ROOT/ops/kernels
{ echo "# $(date -u +%FT%TZ) hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none $* $SRC"
  $W/build_gate/vj_hsaco_gate $OUT && $W/build_gate/vj_isa_scan $OUT && \
  python3 $ROOT/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $W/build_gate \
    --abi-header $K/vj_ds41_verify_tree.hpp --abi-header $K/vj_ds41_verify_attn_abi.hpp --no-atomics \
    --src $K/vj_ds41_verify_rope_ring_m.hiph --src $K/vj_ds41_rope_ring_device.hpp --src $K/vj_ds41_verify_csa_attn_m.hiph \
    --src $K/vj_ds41_verify_csa_reduce_body.hiph --src $K/vj_ds41_verify_tree_idx.hiph --src $K/vj_ds41_verify_tree.hpp \
    --src $K/vj_ds41_csa_attn_ultra_wave.hiph --src $ROOT/$SRC $OUT; echo "exit=$?"; } 2>&1 | tee $W/logs/strict_gate_$NAME.log
