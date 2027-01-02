set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=$MNT/coding/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
f=../src/ops/kernels/vj_dfly2_tiles
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -o tiles.bundle $f.hip
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tiles.bundle --output=tiles.hsaco --unbundle
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 48 --gate-bin-dir $PWD/bin --src $f.hip --kernarg-map $f.kernargs tiles.hsaco
G=../../gate/math_engine
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco tiles.hsaco --proposal ../src/proofs/ram-b6-tiles/static.json --actual-block 256 >compiler2.log
python3 -B -c 'import json; d=json.load(open("compiler2.log"));print(d["verdict"],d["drift_items"])'
