#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; D=/srv/dev-bulk/builds/hy41/astra/down; R=$(realpath ../..); T=/srv/dev/opt/therock-7.12; export TMPDIR=$D ROCM_PATH=$T PATH=$T/bin:$T/lib/llvm/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
num=$1;shift; [[ $num =~ ^[0-9]+$ ]]; O=$D/hand-$num; mkdir -p "$O/mod"; cd ../src
: >$O/lines.txt; : >$O/gate.txt; : >$O/build.txt
"$R/light.sh" cmake -S . -B "$D/cmake" -DVEGAJET_CPU_ONLY=ON >/dev/null
"$R/light.sh" cmake --build "$D/cmake" --target vj_hsaco_gate -j1 >/dev/null
for spec;do
 pair=${spec%:*};v=${spec#*:}; flags=;[[ $v == g1_* ]];
 [[ $v != *b* ]] || flags+=' -DVJ_GU_BURST'; [[ $v != *e* ]] || flags+=' -DVJ_GU_EARLY_WT'; [[ $v != *t* ]] || flags+=' -DVJ_GU_TOGETHER'; [[ $v != *p* ]] || flags+=' -DVJ_GU_PIPE'
 [[ $v != *r* ]] || flags+=' -DVJ_GU_TWO'; [[ $v != *d* ]] || flags+=' -DVJ_GU_EARLY_DH'
 [[ $v != *x* ]] || flags+=' -DVJ_GU_PART=1'; [[ $v != *y* ]] || flags+=' -DVJ_GU_PART=2'
 old=vj_hy41_gu_s64_sl_$pair; k=${old}_v$num; f=$O/mod/vj_hy41_v${num}_gu_s64_sl_$pair.hsaco
 grep -qx "$k stream" ops/kernels/hsaco_gates.txt
 C="$T/bin/hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=${pair%_*} -DVJ_HY_UFMT=${pair#*_} -DVJ_HY_NAME=$k $flags -x hip ${GU_SRC:-ops/kernels/vj_hy41_gu_s64.hip} -o $O/$k.b"
 echo "ROCM_PATH=$T $C" >>$O/build.txt
 "$R/light.sh" $C
 U="clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$k.b --output=$f";echo "$U" >>$O/build.txt; $U
 "$D/cmake/vj_hsaco_gate" "$f"
 for check in hazard_check barrier_check sim_isa_check;do python3 -B tools/hy41_$check.py "$f";done
 python3 -B tools/hy41_fp_check.py "$f:$k" "$D/../../draft2/eng19/mod/$old.hsaco:$old"
 for s in .text .rodata;do
  llvm-objcopy --dump-section "$s=$O/old.bin" "$D/$v/$old.hsaco" "$O/tmp.o"
  llvm-objcopy --dump-section "$s=$O/new.bin" "$f" "$O/tmp.o"
  cmp "$O/old.bin" "$O/new.bin"; echo "$v $k $s identical"
 done
 awk -v k="$k" -v old="$old" '$2==old{$2=old"<"k;print}' "$D/../../draft2/eng19/nx-attn-en3.txt" >> "$O/lines.txt"
 echo "$k stream" >> "$O/gate.txt"
done
(cd "$O/mod"; for m in *.hsaco;do echo "$(sha256sum "$m" | cut -d' ' -f1) $(stat -c %s "$m") $m";done >SHA256SUMS; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -)
echo PASS
