#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
t=vj_ds41_iq1m_bf16_m6
f=../src/ops/kernels/$t.hip
d=hsbf16m6; old=../../main/work/hs50; mkdir -p $d
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
llvm-objdump -d $d/$t.hsaco >bf16m6.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/build --src $f --kernarg-map ${f%.hip}.kernargs $d/$t.hsaco
G=../../gate/math_engine
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $d/$t.hsaco --proposal ../src/proofs/flow-bf16-m6/compiler.json --actual-block 256
mkdir -p joined_bf16m6; rm -f joined_bf16m6/*.hsaco joined_bf16m6/SHA256SUMS
cp $old/*.hsaco joined_bf16m6/
cp $d/$t.hsaco joined_bf16m6/
(cd joined_bf16m6; for x in *.hsaco; do echo "$(sha256sum "$x"|cut -d' ' -f1) $(stat -c%s "$x") $x"; done >SHA256SUMS)
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py joined_bf16m6
S=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
if [ ! -e ggml.o ]; then
  nice -n19 gcc -O2 -ffunction-sections -fdata-sections -I$S/src -I$S/include -c $S/src/ggml-quants.c -o ggml.o
fi
nice -n19 g++ -std=c++17 -I../src -I../src/include -I$S/src -I$S/include -O2 -Wall -Wextra -Wno-attributes -Wno-unknown-pragmas -no-pie -fsanitize=address,undefined ../src/tests/test_iq_bf16_m6.cpp ggml.o -Wl,--gc-sections -o bf16m6cpu
nice -n19 timeout 50 ./bf16m6cpu
