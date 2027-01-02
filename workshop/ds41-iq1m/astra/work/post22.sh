set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=$MNT/coding/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
t=vj_ds41_iq1m_peer_post
f=../src/ops/kernels/$t.hip
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$t.hsaco --unbundle
echo "$t=32" >post22.kernargs
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map post22.kernargs $t.hsaco
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $t.hsaco --proposal ../src/proofs/iq-peer-post/static.json --actual-block 256 >post22.compiler
python3 -B -c 'import json; d=json.load(open("post22.compiler"));print(d["verdict"],d["drift_items"])'
llvm-objdump -d $t.hsaco >post22.isa
! grep -E 'v_(fma|mac)|s_bfe_i64|flat_' post22.isa
