set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=${R:-$MNT/coding/opt/therock-7.12}
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
t=vj_ds41_iq1m_prepare
f=../src/ops/kernels/$t.hip
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$t.hsaco --unbundle
echo "$t=48" >prep23.kernargs
llvm-objdump -d $t.hsaco >prep23.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map prep23.kernargs $t.hsaco
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $t.hsaco --proposal ../src/proofs/iq-qa-window/static.json --actual-block 256 >prep23.compiler
python3 -B -c 'import json; d=json.load(open("prep23.compiler"));print(d["verdict"],d["drift_items"])'
