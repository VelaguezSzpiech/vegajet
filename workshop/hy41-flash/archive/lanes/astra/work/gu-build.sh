#!/bin/bash
set -eu
W=$PWD; D=/srv/dev-bulk/builds/hy41/astra/down; R=$(realpath ../..); T=/srv/dev/opt/therock-7.12; export TMPDIR=$D ROCM_PATH=$T PATH=$T/bin:$T/lib/llvm/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
cd ../src
for v; do
 out=$D/$v; mkdir -p "$out"; j=${v#g}; j=${j%%_*}; flags=; case "$j" in 2|3|6) flags="-DVJ_GU_SHARE=$j";; 1) ;; *) exit 2;; esac
 case $v in
 g1_*d|g1_*r|g1_*x|g1_*y)
  flags=-DVJ_GU_PIPE
  [[ $v != *b* ]] || flags+=' -DVJ_GU_BURST'
  [[ $v != *e* ]] || flags+=' -DVJ_GU_EARLY_WT'
  [[ $v != *t* ]] || flags+=' -DVJ_GU_TOGETHER'
  [[ $v != *r* ]] || flags+=' -DVJ_GU_TWO'
  [[ $v != *d* ]] || flags+=' -DVJ_GU_EARLY_DH'
  [[ $v != *x* ]] || flags+=' -DVJ_GU_PART=1'
  [[ $v != *y* ]] || flags+=' -DVJ_GU_PART=2';;
 g1_p) flags=-DVJ_GU_PIPE;;
 g1_bp) flags='-DVJ_GU_BURST -DVJ_GU_PIPE';;
 g1_bep) flags='-DVJ_GU_BURST -DVJ_GU_EARLY_WT -DVJ_GU_PIPE';;
 g1_betp) flags='-DVJ_GU_BURST -DVJ_GU_EARLY_WT -DVJ_GU_TOGETHER -DVJ_GU_PIPE';;
 g1_b) flags=-DVJ_GU_BURST;; g1_e) flags=-DVJ_GU_EARLY_WT;; g1_t) flags=-DVJ_GU_TOGETHER;;
 g1_be) flags='-DVJ_GU_BURST -DVJ_GU_EARLY_WT';;
 g1_bt) flags='-DVJ_GU_BURST -DVJ_GU_TOGETHER';;
 g1_bet) flags='-DVJ_GU_BURST -DVJ_GU_EARLY_WT -DVJ_GU_TOGETHER';;
 esac
 for pair in 23 21 22 16 18 22_18; do
  k=vj_hy41_gu_s64_sl_$pair
  "$R/light.sh" "$T/bin/hipcc" --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=${pair%_*} -DVJ_HY_UFMT=${pair#*_} -DVJ_HY_NAME=$k $flags -x hip ops/kernels/vj_hy41_gu_s64.hip -o "$out/$k.b"
  clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$out/$k.b --output=$out/$k.hsaco
 done
 "$R/light.sh" "$D/cmake/vj_hsaco_gate" $out/*.hsaco
 "$R/light.sh" python3 -B tools/hy41_hazard_check.py $out/*.hsaco
 "$R/light.sh" python3 -B tools/hy41_barrier_check.py $out/*.hsaco
 "$R/light.sh" python3 -B tools/hy41_sim_isa_check.py $out/*.hsaco
 for f in $out/*.hsaco; do n=${f##*/}; k=${n%.hsaco}; python3 -B tools/hy41_fp_check.py $f:$k $D/../../draft2/eng18/mod/$n:$k;done
 echo "PASS $v"
done
