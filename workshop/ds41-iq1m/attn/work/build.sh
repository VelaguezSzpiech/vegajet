set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
d=$1; old=${3:-../../main/work/hs42}; mkdir -p $d build
opts=()
case $2 in
index) t=vj_ds41_iq1m_radix; f=../src/ops/kernels/$t.hip; opts=(-ffp-contract=off); syms=(vj_ds41_iq1m_{wave_score=2795520,wave_score=2797568,wave_score=8388608,hist=65536,digit=256,count=65536,emit=65536});;
csa) t=vj_ds41_iq1m_csa_f32; f=../src/ops/kernels/vj_ds41_csa.hip; opts=(-DVJ_DS41_CSA_PART=2 -DVJ_IQ_CSA_F32); syms=($t=49152 $t=32768 $t=24576 $t=16384 $t=6144 $t=4096);;
dense) t=vj_ds41_iq1m_dense_f32; f=../src/ops/kernels/$t.hip; syms=(vj_ds41_iq1m_dense_{q5k_f32=393216,q5k_gu_f32=24576,q8_0_f32=40960});;
esac
if [[ $2 == dense ]]; then syms+=(vj_ds41_iq1m_dense_q5k_gu_f32=49152); fi
a=build/$d
hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 "${opts[@]}" -o $a.bundle $f
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$a.bundle --output=$d/$t.hsaco --unbundle
awk '/^vj_/{split($1,f,"=");print f[1]"="(f[2]?f[2]:$2)}' ../src/ops/kernels/$t.kernargs >$a.kernargs
llvm-objdump -d $d/$t.hsaco >$a.isa
python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map $a.kernargs $d/$t.hsaco
python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/attn-$d/p.json "${syms[@]}"
(cd $d; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
