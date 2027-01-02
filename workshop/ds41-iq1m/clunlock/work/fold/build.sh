#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=$PWD/tmp
for f in down pub; do
 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I../src -I../src/include -DVJ_LUT_AHEAD=0 -DVJ_LUT_STEP=1 -DVJ_LUT_GU_T=1024 -DVJ_LUT_DN_T=1024 -DVJ_LUT_GU_VGPR=32 -DVJ_LUT_DN_VGPR=32 -DVJ_LUT_NO_SUM fold/$f.hip -o fold/$f.b
 /opt/rocm/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=fold/$f.b --output=fold/$f.hsaco --unbundle
 cap=32; if [[ $f == pub ]]; then cap=40; fi
 python3 ../src/tools/vj_strict_gate.py --max-vgpr "$cap" --src fold/$f.hip fold/$f.hsaco
done
nice -n19 g++ -O2 -std=c++17 -ffp-contract=off -I../src -I../src/include fold/check.cpp -o fold/check
for f in lut/experts_l7.bin ../../experts/work/q1lut/experts_l4_q1.bin; do nice -n19 fold/check "$f"; done | tee fold/cpu.log
(cd fold; for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$(stat -c%s "$f")" "$f"; done >SHA256SUMS)
