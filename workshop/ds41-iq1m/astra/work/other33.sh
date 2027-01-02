set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
f=../src/ops/kernels/vj_ds41_iq1m_m1_f32.hip
old=../../main/work/hs28
for k in 29 16 17 22; do
case $k in 29) tag=iq1m;;16) tag=iq2xxs;;17) tag=iq2xs;;22) tag=iq2s;; esac
for op in gu down;do
n=0; if [ $op = down ]; then n=1; fi
t=vj_ds41_iq1m_${op}_m1_f32_$tag
a=build33/$t
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -DVJ_IQ_TYPE=$k -DVJ_IQ_OP=$n -o $a.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$a.bundle --output=$a.hsaco --unbundle
cmp $old/$t.hsaco $a.hsaco && echo SAME $t || echo CHANGED $t
done
done
