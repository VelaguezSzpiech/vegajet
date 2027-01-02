set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
id=${1:-53}; kind=q5x4; abi=56
if [ "$id" = 54 ]; then kind=hc8; abi=152; fi
t=vj_ds41_iq1m_prefill_$kind
f=../src/ops/kernels/$t.hip
d=trials/$id; mkdir -p $d
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
llvm-objdump -d $d/$t.hsaco >q$id.isa
printf '%s=%s\n' $t $abi >q$id.kernargs
G=../../gate/math_engine
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $d/$t.hsaco --proposal ../src/proofs/iq-prefill-$kind/compiler.json --actual-block 256 >q$id.compiler
python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1]));print(d["verdict"]);assert d["verdict"]=="VERIFIED_1TO1"' q$id.compiler
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir $PWD/bin --src $f --kernarg-map q$id.kernargs $d/$t.hsaco
