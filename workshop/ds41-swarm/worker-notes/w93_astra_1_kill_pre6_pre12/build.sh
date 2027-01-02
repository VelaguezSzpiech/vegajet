set -eu
export TMPDIR=$PWD HIP_PLATFORM=amd ROCM_PATH=/srv/dev/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
for m in 6 12; do
  def=VJ_MOE_PREP_PRE_ONLY; if [ $m = 12 ]; then def=VJ_MOE_PREP_WIDE; fi
  out=hsaco/vj_ds41_verify_moe_prep_pre$m.hsaco
  flock /tmp/vj-compile-0.lock nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -std=c++17 -Isrc -mllvm -disable-machine-licm -D$def src/ops/kernels/vj_ds41_verify_flat_hc.hip -o bundle$m
  clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=bundle$m --output=$out --unbundle
  python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 $out
  /opt/rocm/llvm/bin/llvm-readelf -n $out > notes$m
  llvm-objdump -d --mcpu=gfx906 $out > isa$m
done
