set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
f=../src/ops/kernels/vj_ds41_iq1m_m1_f32.hip
old=../../main/work/hs50
slug=$1;op=$2;shift 2
d=${OUT:-$slug}; mkdir -p $d build
n=0; grid=147456; if [ $op = down ]; then n=1;grid=163840; fi
for typ in "$@"; do
case $typ in 19) q=iq1s;;29) q=iq1m;;16) q=iq2xxs;;17) q=iq2xs;;22) q=iq2s;; esac
t=vj_ds41_iq1m_${op}_m1_f32_$q
a=build/$t
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -DVJ_IQ_TYPE=$typ -DVJ_IQ_OP=$n -o $a.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$a.bundle --output=$d/$t.hsaco --unbundle
echo "$t=48" >$a.kernargs
llvm-objdump -d $d/$t.hsaco >$a.isa
if [ "$op" = down ]; then nice -n19 python3 -B ../src/tests/check_iq_down_slot.py <$a.isa; fi
if [ "$slug" = unchanged ]; then cmp $d/$t.hsaco ${REF:-$old}/$t.hsaco; echo "MATCH $t"; continue; fi
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/../../astra/work/bin --src $f --kernarg-map $a.kernargs $d/$t.hsaco
nice -n19 python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/$slug/p.json "$t=$grid"
done
