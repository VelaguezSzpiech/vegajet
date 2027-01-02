#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
t=vj_ds41_iq1m_post_hc_m6
f=../src/ops/kernels/$t.hip
d=hsposthcm6; old=../../main/work/hs50; mkdir -p $d
nice -n19 cmake --build build -j4 --target vj_hsaco_gate
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
llvm-objdump -d $d/$t.hsaco >posthcm6.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir $PWD/build --src $f --kernarg-map ${f%.hip}.kernargs $d/$t.hsaco
G=../../gate/math_engine
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $d/$t.hsaco --proposal ../src/proofs/flow-post-hc-m6/compiler.json --actual-block 256
nice -n19 g++ -std=c++17 -I../src -I../src/include -O2 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas -no-pie -fsanitize=address,undefined ../src/tests/test_iq_post_hc_m6.cpp -o posthcm6cpu
nice -n19 timeout 30 ./posthcm6cpu
