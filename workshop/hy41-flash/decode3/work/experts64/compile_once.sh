#!/bin/bash
# compile_one.sh [NAME]   one kernel file of w-one with the recipe of modcheck.py (FAST, rocm-6.4.1); prints registers, spills and bytes of every kernel
set -euo pipefail; m=${1:-vj_hy41_prefill_one}; S=/srv/dev-bulk/builds/hy41/decode3/w-one; O=/srv/dev-bulk/builds/hy41/decode3/once/isa; R=/opt/rocm-6.4.1; cd $S; export TMPDIR=$O
/srv/dev/projects/hy41-flash/light.sh $R/bin/hipcc --genco --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=fast -Wno-pass-failed -I$S -I$S/ops/kernels -mllvm -disable-machine-licm -o $O/$m.bundle ops/kernels/$m.hip
$R/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/$m.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$m.hsaco
$R/llvm/bin/llvm-objdump -d $O/$m.hsaco > $O/$m.s
$R/llvm/bin/llvm-readelf --notes $O/$m.hsaco | awk '/\.name: +vj_/{n=$2} /group_segment_fixed_size/{g=$2} /private_segment_fixed_size/{p=$2} /sgpr_count/{s=$2} /sgpr_spill_count/{sp=$2} /vgpr_count/{v=$2} /vgpr_spill_count/{vp=$2} /\.wavefront_size/{print n,"vgpr",v,"sgpr",s,"spills",sp+vp,"scratch",p,"lds",g}'
$R/llvm/bin/llvm-readelf -sW $O/$m.hsaco | awk '$4=="FUNC"{print $8,"bytes",$3}'
