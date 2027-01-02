#!/bin/bash
set -eu
export ROCM_PATH=$HOME/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
export TMPDIR=$PWD/tmp
mkdir -p tmp hsaco
exec 9</tmp/vj-compile-0.lock
flock 9
build() {
  local o=vj_ds41_verify_$1 s=src/ops/kernels/vj_ds41_verify_$2.hip; shift 2
  echo "$o"
  nice -n15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -Isrc "$@" -o tmp/$o.bundle "$s"
  clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$o.bundle --output=hsaco/$o.hsaco --unbundle
  local abi=()
  case $o in
    *woa_v3) abi=(--abi-header src/ops/kernels/vj_ds41_verify_gu_woa_v3.hpp);;
    *macro_router_m1) abi=(--kernarg-map src/ops/kernels/vj_ds41_verify_macro.abi);;
    *compact) abi=(--kernarg-map src/ops/kernels/vj_ds41_verify_compact.kernargs);;
    *router_*_v3) abi=(--abi-header src/ops/kernels/vj_ds41_verify_router_v3.hpp);;
    *dense_v5_m1) abi=(--kernarg-map src/ops/kernels/vj_ds41_verify_sol_v2.abi);;
  esac
  python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 "${abi[@]}" hsaco/$o.hsaco
}
licm='-mllvm -disable-machine-licm'
build dense_v5_m1 dense_v5_m1 $licm
build pmc_gu4 gu_compact -DVJ_VERIFY_MAXM=4 -DVJ_VERIFY_PMC $licm
build pmc_down4 down_v5 -DVJ_VERIFY_MAXM=4 -DVJ_VERIFY_PMC $licm
build ar_post_v5 ar_post_v5
build router_logits_v3 router_v3 -ffp-contract=off
build router_top6_v3 router_v3 -ffp-contract=off -DVJ_DS41_VERIFY_ROUTER_V3_TOP6
build compact compact
build woa_v3 woa_v3
build macro_router_m1 macro_router_m1
