set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
d=hs26$1
old=../../main/work/hs25
mkdir -p $d build26
cp $old/*.hsaco $d/
case $1 in
a) t=vj_ds41_iq1m_dense_f32; proof=iq-dense-wave; syms=(vj_ds41_iq1m_dense_{q5k_f32=393216,q5k_gu_f32=24576,q8_0_f32=40960});;
b) t=vj_ds41_iq1m_dense; proof=iq-router-ilp; syms=(vj_ds41_iq1m_dense_{bf16=12288,q5k=393216,q5k_gu=24576,q8_0=40960});;
esac
f=../src/ops/kernels/$t.hip
a=build26/$t
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $a.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$a.bundle --output=$d/$t.hsaco --unbundle
awk '/^vj_/{split($1,f,"=");print f[1]"="(f[2]?f[2]:$2)}' ${f%.hip}.kernargs >$a.kernargs
llvm-objdump -d $d/$t.hsaco >$a.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map $a.kernargs $d/$t.hsaco
nice -n19 python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/$proof/p.json "${syms[@]}"
(cd $d; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
