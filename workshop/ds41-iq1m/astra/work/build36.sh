set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
t=vj_ds41_iq1m_radix
f=../src/ops/kernels/$t
d=hs36; old=../../main/work/hs34; mkdir -p $d; cp $old/*.hsaco $d/
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -fuse-cuid=none -std=c++17 -o $t.bundle $f.hip
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
llvm-objdump -d $d/$t.hsaco >list36.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir $PWD/bin --src $f.hip --kernarg-map $f.kernargs $d/$t.hsaco
llvm-objdump -d $old/$t.hsaco >list34.isa
cmp <(awk '/<vj_ds41_iq1m_wave_score>:/ {p=1}p{print}' list34.isa) <(awk '/<vj_ds41_iq1m_wave_score>:/ {p=1}p{print}' list36.isa)
G=../../gate/math_engine
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $d/$t.hsaco --proposal ../src/proofs/iq-radix/wave_score.json --actual-block 256 >wave36.compiler
python3 -B -c 'import json; d=json.load(open("wave36.compiler"));print(d["verdict"]);assert d["verdict"]=="VERIFIED_1TO1"'
nice -n19 python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/iq-list-emit/p.json vj_ds41_iq1m_hist=65536 vj_ds41_iq1m_digit=256 vj_ds41_iq1m_count=65536 vj_ds41_iq1m_emit=65536
(cd $d; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py $d
