set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=$MNT/coding/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
t=vj_ds41_hc_pre_v2
f=../src/ops/kernels/$t.hip
d=hs35; old=../../main/work/hs34; mkdir -p $d; cp $old/*.hsaco $d/
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
llvm-objdump -d $d/$t.hsaco >pairs35.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map hc21.kernargs $d/$t.hsaco
nice -n19 python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/iq-hc-pairs/p.json "$t=11264"
(cd $d; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py $d
