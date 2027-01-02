#!/bin/bash
# gu64var.sh TAG LANES "-Dflags" [FMT]   gate/up in tiles of 64 rows: modules, bit comparison and time in the simulator
cd /srv/dev/projects/hy41-flash/split/work; B=/srv/dev-bulk/builds/hy41/split8; export O=$B/x64-$1; mkdir -p $O/mod; F="${4:-23 21 22 16 18}"
for x in 23:row1_iq4xs 21:row1_iq3s 18:unit_iq3xxs 22:unit_iq2s 16:unit_iq2xxs; do cp -f $B/mod/gu${x%%:*}.hsaco $O/mod/vj_hy41_gu_${x#*:}.hsaco; done; cp -f $B/x64/mod/vj_kfd_base.hsaco $O/mod/
X="$3" bash ../../light.sh bash $PWD/x64.sh hipgu "$F" > x64-$1.build 2>&1; cp $B/x64/probegu $O/probegu
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
PROBE=probegu X64_LANES=$2 bash x64sim.sh $1 $F > x64-$1.out 2>&1
