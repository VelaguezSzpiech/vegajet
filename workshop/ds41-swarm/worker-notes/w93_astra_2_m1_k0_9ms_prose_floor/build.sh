set -eu
export TMPDIR=$PWD XDG_CACHE_HOME=$PWD ROCM_PATH=$HOME/therock-7.12
export PATH=$ROCM_PATH/lib/llvm/bin:$ROCM_PATH/bin:$PATH
exec 9</tmp/vj-compile-0.lock
flock 9
for n in vj_ds41_verify_wob_ar_v6_m1 vj_ds41_verify_woa_quant_m1 vj_ds41_verify_moe_prep_fused vj_ds41_verify_moe_prep_pre6; do
 src=$n; flags=''; if [[ $n == *pre6 ]]; then src=vj_ds41_verify_flat_hc; flags=-DVJ_MOE_PREP_PRE_ONLY; fi
 nice -n15 "$ROCM_PATH/bin/hipcc" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm -Isrc -Isrc/ops/kernels $flags src/ops/kernels/$src.hip -o $n.bundle
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.bundle --output=hsaco/$n.hsaco --unbundle
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 hsaco/$n.hsaco
 done
