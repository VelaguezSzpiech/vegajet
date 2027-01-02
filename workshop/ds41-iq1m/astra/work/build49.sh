set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
t=vj_ds41_iq1m_prefill_pair
f=../src/ops/kernels/$t.hip
d=trials/49; mkdir -p $d
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
llvm-objdump -d $d/$t.hsaco >pair49.isa
printf '%s=48\n' $t >pair49.kernargs
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir $PWD/bin --src $f --kernarg-map pair49.kernargs $d/$t.hsaco
G=../../gate/math_engine
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $d/$t.hsaco --proposal ../src/proofs/iq-prefill-pair/compiler.json --actual-block 256 >pair49.compiler
python3 -B -c 'import json; d=json.load(open("pair49.compiler"));print(d["verdict"]);assert d["verdict"]=="VERIFIED_1TO1"'
