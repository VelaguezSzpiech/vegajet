#!/bin/bash
# ready.sh   forecast of the variant with halves ready in memory (scalar loads), format 23: gu into r4, down into s4
cd /srv/dev/projects/hy41-flash/split/work; B=/srv/dev-bulk/builds/hy41/split8; export X64_READY=1 X64_LANES=128
for r in "hipgu r4 probegu g4" "hip s4 probe w4"; do set -- $r; O=$B/x64-$2; X="-DVJ_X64_WAVES=2 -DVJ_X64_READY=1" O=$O bash ../../light.sh bash $PWD/x64.sh $1 23
 cp -n $B/x64-$4/mod/*.hsaco $O/mod/; (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS); done
bash ../../light.sh bash $PWD/x64.sh probe
cp $B/x64/probegu $B/x64-r4/; cp $B/x64/probe $B/x64-s4/
(O=$B/x64-r4 PROBE=probegu bash x64sim.sh r4 23 > x64-r4.out 2>&1) & (O=$B/x64-s4 bash x64sim.sh s4 23 > x64-s4.out 2>&1) & wait
