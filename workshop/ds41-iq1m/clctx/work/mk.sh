#!/bin/bash
# mk.sh NAME MODDIR  one kernel object of clctx/src into a module folder, with its line in SHA256SUMS
set -e; W=/srv/dev/projects/ds41-iq1m/clctx/work; S=$W/../src; n=$1; D=$W/mod/$2; export TMPDIR=$W/tmp
C=/opt/rocm-6.4.1; B=$C/lib/llvm/bin; export ROCM_PATH=$C PATH=$C/bin:$B:$PATH
taskset -c 0-8,12-20 nice -n19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include -o $W/tmp/$n.b $S/ops/kernels/$n.hip
$B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$W/tmp/$n.b --output=$W/tmp/$n.hsaco --unbundle
rm -f $W/tmp/$n.b $D/$n.hsaco; mv $W/tmp/$n.hsaco $D/; cd $D
grep -v " $n.hsaco\$" SHA256SUMS > s.new || true; echo "$(sha256sum < $n.hsaco | cut -d' ' -f1) $(stat -c %s $n.hsaco) $n.hsaco" >> s.new; rm SHA256SUMS; mv s.new SHA256SUMS   # new files, the other folder shares the old ones
awk '{print $1"  "$3}' SHA256SUMS | sha256sum --quiet -c -
$B/llvm-readelf --notes $n.hsaco | grep -E "vgpr_count|sgpr_count|spill|group_segment_f|private_segment_f" | tr -s ' \n' ' '; echo; tail -1 SHA256SUMS
