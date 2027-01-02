set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=${R:-/opt/rocm-6.4.1}
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
d=hs30; mkdir -p $d; cp hs29/*.hsaco $d/
t=vj_ds41_iq1m_radix
f=../src/ops/kernels/$t
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -fuse-cuid=none -std=c++17 -o $t.bundle $f.hip
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
llvm-objdump -d $d/$t.hsaco >radix30.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir $PWD/bin --src $f.hip --kernarg-map $f.kernargs $d/$t.hsaco
for k in wave_score hist digit count emit; do
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $d/$t.hsaco --proposal ../src/proofs/iq-radix/$k.json --actual-block 256 >$k.compiler
python3 -B -c "import json; d=json.load(open('$k.compiler'));print(d['verdict'],d['drift_items'])"
done
(cd $d; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
