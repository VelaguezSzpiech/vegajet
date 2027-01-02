set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=${R:-$MNT/coding/opt/therock-7.12}
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
d=hs27; old=../../main/work/hs25
mkdir -p $d build27
cp $old/*.hsaco $d/
f=../src/ops/kernels/vj_ds41_csa.hip
t=vj_ds41_iq1m_csa_f32
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -DVJ_DS41_CSA_PART=2 -DVJ_IQ_CSA_F32 -o build27/$t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=build27/$t.bundle --output=$d/$t.hsaco --unbundle
llvm-objdump -d $d/$t.hsaco >build27/$t.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map ../src/ops/kernels/$t.kernargs $d/$t.hsaco
nice -n19 python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/iq-csa-planes/p.json $t=24576 $t=16384 $t=6144 $t=4096
(cd $d; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
