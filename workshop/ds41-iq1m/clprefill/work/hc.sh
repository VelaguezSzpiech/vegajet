#!/bin/bash
# hc.sh NAME SRC FLAGS...  compile one kernel object
W=/srv/dev/projects/ds41-iq1m/clprefill/work; S=/srv/dev/projects/ds41-iq1m/clprefill/src; C=/opt/rocm-6.4.1; n=$1 s=$2; shift 2
export TMPDIR=$W/tmp PATH=$C/bin:$C/lib/llvm/bin:$PATH ROCM_PATH=$C
nice -n10 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include "$@" -o $W/tmp/$n.b $S/$s && $C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$W/tmp/$n.b --output=${OUT:-$W/mod}/$n.hsaco --unbundle || { echo FAIL $n; exit 1; }
$C/lib/llvm/bin/llvm-readelf --notes ${OUT:-$W/mod}/$n.hsaco | awk -v n=$n '/\.name: +vj/{k=$2}/sgpr_count|vgpr_count|spill_count|group_segment|private_segment_fixed/{s=s" "$1$2}END{print n,s}'
