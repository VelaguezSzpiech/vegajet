set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=$MNT/coding/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
t=vj_ds41_hc_pre_v2
f=../src/ops/kernels/$t.hip
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$t.hsaco --unbundle
echo "$t=152" >hc21.kernargs
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir $PWD/bin --src $f --kernarg-map hc21.kernargs $t.hsaco
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $t.hsaco --proposal ../src/proofs/iq-hc-pre/static.json --actual-block 256 >hc21.compiler
python3 -B -c 'import json; d=json.load(open("hc21.compiler"));print(d["verdict"],d["drift_items"])'
