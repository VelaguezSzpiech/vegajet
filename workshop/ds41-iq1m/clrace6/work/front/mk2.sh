#!/bin/bash
# the engine's own sources: fr.hsaco (front) and fg.hsaco (front_gu)
. /srv/dev/projects/ds41-iq1m/clrace6/work/front/env.sh; cd $FD; B=/opt/rocm-6.4.1/lib/llvm/bin
for x in "fr front -ffp-contract=off" "fg front_gu"; do set -- $x; n=$1; f=$2; shift 2
$R hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none "$@" -std=c++17 -I $S -I $S/include -o $n.b $S/ops/kernels/vj_ds41_iq1m_$f.hip 2>$n.err || { grep -m8 -A3 error $n.err; exit 1; }
$B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.b --output=$n.hsaco --unbundle
$B/llvm-readelf --notes $n.hsaco | grep -E "\.name:  *vj|vgpr_count|vgpr_spill|private_segment_f" | tr -s ' \n' ' '; echo; done
