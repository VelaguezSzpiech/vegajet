#!/bin/bash
# Prepare a same-grid down variant only, never just rename a different grid.
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; R=$(realpath ../..); D=/srv/dev-bulk/builds/hy41/astra/down
v=$1; fmt=$2; num=$3
[[ $v == 768_* && $num =~ ^[0-9]+$ && $fmt =~ ^(18|21|23)$ ]] || exit 2
case $v in 768_[rjf]*) source ./ahead7.sh; ahead_flags "$v";;768_s) flags=-DVJ_SL_STRIPS;;768_w) flags=-DVJ_SL_WINNER;;768_a) flags=-DVJ_SL_EARLY;;768_l) flags=-DVJ_SL_SEPARATE;;768_la) flags='-DVJ_SL_SEPARATE -DVJ_SL_EARLY';;*) exit 2;;esac
old=vj_hy41_down_sl_$fmt; k=${old}_v$num; O=$D/hand-$num; mkdir -p "$O/mod"; f=$O/mod/vj_hy41_v${num}_down_sl_$fmt.hsaco
export TMPDIR=$D ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
cd ../src
# Require manifest registration before rebuilding the gate.
grep -qx "$k tiled" ops/kernels/hsaco_gates.txt
C="hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -DVJ_HY_VGPR=32 -DVJ_SL_G=768 -DVJ_HY_FMT=$fmt -DVJ_HY_NAME=$k $flags -x hip ops/kernels/vj_hy41_down_sl.hip"
echo "$C -o $O/$k.b" > "$O/build-$fmt.txt"
"$R/light.sh" $C -o "$O/$k.b"
unpack="clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$k.b --output=$f"
echo "$unpack" >> "$O/build-$fmt.txt"
$unpack
# Same instructions after changing the public name. If address constants moved, rescore.
for s in .text .rodata;do
 llvm-objcopy --dump-section "$s=$O/old.bin" "$D/dp${v}_$fmt.hsaco" "$O/tmp.o"
 llvm-objcopy --dump-section "$s=$O/new.bin" "$f" "$O/tmp.o"
 cmp "$O/old.bin" "$O/new.bin"
done
"$R/light.sh" cmake -S . -B "$D/cmake" -DVEGAJET_CPU_ONLY=ON >/dev/null
"$R/light.sh" cmake --build "$D/cmake" --target vj_hsaco_gate -j1 >/dev/null
"$D/cmake/vj_hsaco_gate" "$f"
for check in hazard_check barrier_check sim_isa_check;do python3 -B tools/hy41_$check.py "$f";done
python3 -B tools/hy41_fp_check.py "$f:$k" "$D/../../draft2/eng19/mod/$old.hsaco:$old"
(cd "$O/mod";for m in *.hsaco;do echo "$(sha256sum "$m" | cut -d' ' -f1) $(stat -c %s "$m") $m";done >SHA256SUMS)
awk -v k="$k" -v old="$old" '$2==old{$2=old"<"k;print}' "$D/../../draft2/eng19/nx-attn-en3.txt" > "$O/line-$fmt.txt"
echo "$k tiled" > "$O/gate-$fmt.txt"
