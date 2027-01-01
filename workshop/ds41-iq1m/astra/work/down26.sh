set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=${R:-/opt/rocm-6.4.1}
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
d=hs26c; old=../../main/work/hs25
mkdir -p $d build26
cp $old/*.hsaco $d/
f=../src/ops/kernels/vj_ds41_iq1m_m1_f32.hip
bad=0; syms=()
for k in "$@"; do
case $k in 19) tag=iq1s;;29) tag=iq1m;;16) tag=iq2xxs;;17) tag=iq2xs;;22) tag=iq2s;; esac
t=vj_ds41_iq1m_down_m1_f32_$tag
syms+=("$t=163840")
a=build26/$t
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -DVJ_IQ_TYPE=$k -DVJ_IQ_OP=1 -o $a.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$a.bundle --output=$d/$t.hsaco --unbundle
echo "$t=48" >$a.kernargs
llvm-objdump -d $d/$t.hsaco >$a.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map $a.kernargs $d/$t.hsaco || bad=1
done
[[ $bad == 0 ]]
nice -n19 python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/iq-down-pair/p.json "${syms[@]}"
(cd $d; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
