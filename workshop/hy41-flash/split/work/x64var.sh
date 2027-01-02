#!/bin/bash
# x64var.sh TAG LANES "-Dflags" [FMT]   a variant of down_x64 in its own folder: modules, simulator with the bit comparison
cd /srv/dev/projects/hy41-flash/split/work; B=/srv/dev-bulk/builds/hy41/split8; export O=$B/x64-$1; mkdir -p $O/mod; cp -n $B/x64/mod/vj_kfd_base.hsaco $B/x64/mod/vj_hy41_down_{row1,unit}*.hsaco $O/mod/
X="$3" bash ../../light.sh bash $PWD/x64.sh hip "${4:-23 21 18}" > x64-$1.build 2>&1; cp $B/x64/probe $O/probe
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
X64_LANES=$2 bash x64sim.sh $1 ${4:-23 21 18} > x64-$1.out 2>&1
