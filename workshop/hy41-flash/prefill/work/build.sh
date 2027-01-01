#!/bin/bash
# build.sh FILE.hip [extra flags]: code object, disassembly and register table into /srv/dev-bulk/builds/hy41/prefill; one turn of heavy.sh
S=${S:-/srv/dev/projects/hy41-flash/prefill/src}; O=${O:-/srv/dev-bulk/builds/hy41/prefill}; mkdir -p $O; n=$(basename $1 .hip); f=$1; shift; L=/opt/rocm-6.4.1/lib/llvm/bin
/srv/dev/projects/hy41-flash/light.sh bash -c "set -e; cd $S; /opt/rocm-6.4.1/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -ffp-contract=fast -Wno-pass-failed -I$S -I$S/ops/kernels -mllvm -disable-machine-licm $* -o $O/$n.bundle $f
$L/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco --unbundle; $L/llvm-objdump -d --mcpu=gfx906 $O/$n.hsaco > $O/$n.s
$L/llvm-readelf --notes $O/$n.hsaco > $O/$n.notes"
grep -E '^ *\.(name|vgpr_count|sgpr_count|vgpr_spill_count|sgpr_spill_count|group_segment_fixed_size): ' $O/$n.notes | grep -vE 'name: +(a|global|hidden)' | paste - - - - - - | awk '{print $4, "vgpr", $10, "spill", $12, "sgpr", $6, "spill", $8, "lds", $2}'
