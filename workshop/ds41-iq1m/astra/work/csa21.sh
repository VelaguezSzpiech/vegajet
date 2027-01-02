set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=$MNT/coding/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
f=../src/ops/kernels/vj_ds41_csa.hip
t=vj_ds41_iq1m_csa_f32
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -DVJ_DS41_CSA_PART=2 -DVJ_IQ_CSA_F32 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$t.hsaco --unbundle
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map ../src/ops/kernels/$t.kernargs $t.hsaco
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $t.hsaco --proposal ../src/proofs/iq-csa32/static.json --actual-block 256 >csa21.compiler
python3 -B -c 'import json; d=json.load(open("csa21.compiler"));print(d["verdict"],d["drift_items"])'
