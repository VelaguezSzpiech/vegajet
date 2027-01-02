set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=${R:-/opt/rocm-6.4.1}
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
f=../src/ops/kernels/vj_ds41_iq1m_m1_f32.hip
old=../../main/work/hs28
for op in "$@"; do
d=hs33$op; mkdir -p $d build33; cp $old/*.hsaco $d/
n=0; grid=147456; if [ $op = down ]; then n=1;grid=163840; fi
t=vj_ds41_iq1m_${op}_m1_f32_iq1s
a=build33/$t
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=$n -o $a.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$a.bundle --output=$d/$t.hsaco --unbundle
echo "$t=48" >$a.kernargs
llvm-objdump -d $d/$t.hsaco >$a.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map $a.kernargs $d/$t.hsaco && nice -n19 python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/iq-offset-$op/p.json "$t=$grid" || { echo FAIL; continue; }
(cd $d; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
done
