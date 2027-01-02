#!/usr/bin/env bash
# Build linear objects from the golden repo and from the lane; byte-compare the code objects.
set -uo pipefail
W=/srv/dev-bulk/vj-ds41-swarm/w87_astra_4_tree_top2_prose
HIPCC=/srv/dev-bulk/vj-ds41-swarm/bin/hipcc
BUND=/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler
mkdir -p $W/linear_cmp
build() { # tag root name src flags...
  local tag=$1 root=$2 name=$3 src=$4; shift 4
  $HIPCC --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$root" "$@" -o $W/linear_cmp/$tag.$name.b "$root/$src" 2>/dev/null || { echo "BUILD FAIL $tag $name"; return; }
  $BUND --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$W/linear_cmp/$tag.$name.b --output=$W/linear_cmp/$tag.$name.hsaco --unbundle
  rm -f $W/linear_cmp/$tag.$name.b
}
LIST=(
 "vj_ds41_verify_rope_ring_m ops/kernels/vj_ds41_csa.hip -DVJ_DS41_CSA_PART=4"
 "vj_ds41_verify_csa_attn_m ops/kernels/vj_ds41_csa.hip -DVJ_DS41_CSA_PART=5"
 "vj_ds41_verify_csa_splitkv_m ops/kernels/vj_ds41_csa.hip -DVJ_DS41_CSA_PART=6"
 "vj_ds41_verify_idx_m ops/kernels/vj_ds41_csa.hip -DVJ_DS41_CSA_PART=7"
 "vj_ds41_verify_idx_m12 ops/kernels/vj_ds41_csa.hip -DVJ_DS41_CSA_PART=7 -DVJ_VERIFY_M12"
 "vj_ds41_csa ops/kernels/vj_ds41_csa.hip -DVJ_DS41_CSA_PART=1"
 "vj_ds41_csa_attn_ultra ops/kernels/vj_ds41_csa.hip -DVJ_DS41_CSA_PART=3"
 "vj_ds41_verify_macro_attn ops/kernels/vj_ds41_verify_macro_attn.hip"
 "vj_ds41_verify_macro_reduce ops/kernels/vj_ds41_verify_macro_reduce.hip"
 "vj_ds41_verify_macro_chain ops/kernels/vj_ds41_verify_macro_chain.hip"
 "vj_ds41_verify_macro_select ops/kernels/vj_ds41_verify_macro_select.hip"
)
for e in "${LIST[@]}"; do
  set -- $e; n=$1; src=$2; shift 2
  build base /srv/dev-bulk/vj-ds41-swarm/repo $n $src "$@" &
  build lane $W/lane $n $src "$@" &
  wait
  a=$(sha256sum < $W/linear_cmp/base.$n.hsaco | cut -c1-16); b=$(sha256sum < $W/linear_cmp/lane.$n.hsaco | cut -c1-16)
  [ "$a" = "$b" ] && echo "IDENTICAL $n $a" || echo "DIFFERENT $n base=$a lane=$b"
done
