#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
d=hspostprep6; old=../../main/work/hs50; mkdir -p $d
nice -n19 cmake --build build -j4 --target vj_hsaco_gate
for t in vj_ds41_iq1m_post_m6 vj_ds41_iq1m_prepare_m6; do
  f=../src/ops/kernels/$t.hip
  nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
  nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
  llvm-objdump -d $d/$t.hsaco >${t}.isa
  nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/build --src $f --kernarg-map ${f%.hip}.kernargs $d/$t.hsaco
done
G=../../gate/math_engine
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $d/vj_ds41_iq1m_post_m6.hsaco --proposal ../src/proofs/flow-post-prepare-m6/compiler_post.json --actual-block 256
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $d/vj_ds41_iq1m_prepare_m6.hsaco --proposal ../src/proofs/flow-post-prepare-m6/compiler_prepare.json --actual-block 256
mkdir -p joined_postprep6; rm -f joined_postprep6/*.hsaco joined_postprep6/SHA256SUMS
cp $old/*.hsaco joined_postprep6/
cp hsbf16m6/vj_ds41_iq1m_bf16_m6.hsaco joined_postprep6/
cp $d/*.hsaco joined_postprep6/
(cd joined_postprep6; for x in *.hsaco; do echo "$(sha256sum "$x"|cut -d' ' -f1) $(stat -c%s "$x") $x"; done >SHA256SUMS)
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py joined_postprep6
nice -n19 g++ -std=c++17 -I../src -I../src/include -O2 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas -no-pie -fsanitize=address,undefined ../src/tests/test_iq_post_prepare_m6.cpp -o postprep6cpu
nice -n19 timeout 30 ./postprep6cpu
