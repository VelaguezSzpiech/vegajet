#!/bin/bash
set -euo pipefail
D=/srv/dev-bulk/builds/hy41/astra/down; R=$(realpath ../..); T=/srv/dev/opt/therock-7.12; export TMPDIR=$D ROCM_PATH=$T PATH=$T/bin:$T/lib/llvm/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
out=$D/role6;mkdir -p "$out/mod";cd ../src
"$R/light.sh" cmake -S . -B "$D/cmake" -DVEGAJET_CPU_ONLY=ON >/dev/null
"$R/light.sh" cmake --build "$D/cmake" --target vj_hsaco_gate -j1 >/dev/null
: >"$out/build.txt"
for pair in ${PAIRS:-21 22 16 18 22_18 23};do
 overlap=1; if [[ $pair == 23 ]];then overlap=${OVERLAP23:-0};fi
 old=vj_hy41_gu_s64_sl_$pair; k=vj_hy41_gu_s64_sl_role6_$pair; flags='-DVJ_GU_SHARE=3 -DVJ_GU_ROLE6'
 [[ $pair == 22_18 ]] || flags+=' -DVJ_GU_PIPE'
 [[ $pair == 16 || $pair == 22_18 ]] || flags+=' -DVJ_GU_BURST'
 [[ $pair != 21 ]] || flags+=' -DVJ_GU_EARLY_WT'
 f=$out/mod/$k.hsaco
 C="$T/bin/hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=32 -DVJ_HY_OVERLAP_U=$overlap -DVJ_HY_GFMT=${pair%_*} -DVJ_HY_UFMT=${pair#*_} -DVJ_HY_NAME=$k $flags -x hip ops/kernels/vj_hy41_gu_s64.hip -o $out/$k.b"
 U="clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$out/$k.b --output=$f"
 printf 'ROCM_PATH=%s %s\n%s\n' "$T" "$C" "$U" >>"$out/build.txt"
 "$R/light.sh" $C; $U
 "$D/cmake/vj_hsaco_gate" "$f"
 for test in barrier hazard sim_isa;do python3 -B tools/hy41_${test}_check.py "$f";done
 python3 -B tools/hy41_fp_check.py "$f:$k" "$D/../../draft2/eng24/mod/$old.hsaco:$old"
done
(cd "$out/mod";for m in *.hsaco;do echo "$(sha256sum "$m" | cut -d' ' -f1) $(stat -c %s "$m") $m";done >SHA256SUMS)
echo 'PASS role6'
