set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=$MNT/coding/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
nice -n19 cmake -S ../src -B build -DVEGAJET_CPU_ONLY=ON >b6cmake.log
nice -n19 cmake --build build -j4 --target vj_hsaco_gate vj_isa_scan >>b6cmake.log
cp build/vj_{hsaco_gate,isa_scan} bin/
for t in "$@"; do
 f=../src/ops/kernels/vj_dfly2_$t
 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -o $t.bundle $f.hip
 nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$t.hsaco --unbundle
 limit=40; if test "$t" = attn; then limit=48; fi
 nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr $limit --gate-bin-dir $PWD/bin --src $f.hip --kernarg-map $f.kernargs $t.hsaco
 nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $t.hsaco --proposal ../src/proofs/ram-b6-$t/static.json --actual-block 256 >$t.compiler
 python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1]));print(d["verdict"],d["drift_items"])' $t.compiler
done
