#!/bin/bash
# mk.sh NAME SRC [flags]  SRC.hip -> NAME.hsaco
. /srv/dev/projects/ds41-iq1m/clrace6/work/front/env.sh; cd $FD; n=$1; f=$2; shift 2
$R hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -ffp-contract=off -std=c++17 -I $S -I $S/include -I . "$@" -o $n.b $f.hip 2>$n.err || { grep -m8 -A3 error $n.err; exit 1; }
B=/opt/rocm-6.4.1/lib/llvm/bin; $B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.b --output=$n.hsaco --unbundle
$B/llvm-readelf --notes $n.hsaco | grep -E "\.name:  *vj|vgpr_count|sgpr_count|spill|group_segment_f|private_segment_f" | tr -s ' \n' ' '; echo; $B/llvm-objdump -d $n.hsaco > $n.s
