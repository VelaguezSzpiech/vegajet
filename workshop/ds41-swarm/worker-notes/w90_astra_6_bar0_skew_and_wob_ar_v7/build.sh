set -eu
export TMPDIR=$PWD
l=/srv/dev/opt/therock-7.12/lib/llvm/bin
k=vj_ds41_verify_wob_ar_v6
h=hsaco/$k.hsaco
nice -n 15 ../bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I. ops/kernels/$k.hip -o code.bundle
$l/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=code.bundle --output=$h --unbundle
python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 $h
$l/llvm-objdump -d $h > isa.log
/opt/rocm/llvm/bin/llvm-readelf -n $h > notes.log
rg 'vgpr_count|sgpr_count|fixed_size|spill_count|hidden_block_count_x|\.offset: +232' notes.log
