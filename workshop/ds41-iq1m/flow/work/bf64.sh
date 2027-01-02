set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
t=vj_ds41_iq1m_dense
f=../src/ops/kernels/$t.hip
d=hsbf64; old=../../main/work/hs42; mkdir -p $d
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $t.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$t.bundle --output=$d/$t.hsaco --unbundle
awk '/^vj_/{split($1,f,"=");print f[1]"="(f[2]?f[2]:$2)}' ${f%.hip}.kernargs >bf.kernargs
llvm-objdump -d $d/$t.hsaco >bf64.isa
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/build --src $f --kernarg-map bf.kernargs $d/$t.hsaco
nice -n19 python3 -B ../../gate/prove_objects.py $d $old ../src/proofs/flow-bf64/p.json vj_ds41_iq1m_dense_{bf16=24576,bf16=6144,bf16=12288,q5k=393216,q5k_gu=24576,q8_0=40960,bf16=16384,bf16=131072,bf16=65536,bf16=1024,bf16=4096}
mkdir -p joinedbf; cp $old/*.hsaco joinedbf/; cp $d/*.hsaco joinedbf/
(cd joinedbf; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py joinedbf
