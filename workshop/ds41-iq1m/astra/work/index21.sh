set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=$MNT/coding/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
for k in "$@";do
if [ "$k" = select ]; then t=vj_ds41_csa; flag=-DVJ_DS41_CSA_PART=1; else t=vj_ds41_ikey_mx4;flag=;fi
f=../src/ops/kernels/$t.hip
if [ "$k" = select ]; then t=vj_ds41_iq1m_index; flag="$flag -DVJ_IQ_INDEX_BASE";fi
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 $flag -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$t.hsaco --unbundle
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 48 --gate-bin-dir $PWD/bin --src $f $t.hsaco
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $t.hsaco --proposal ../src/proofs/iq-index/$k.json --actual-block 256 >$k.compiler
python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1]));print(d["verdict"],d["drift_items"])' $k.compiler
done
