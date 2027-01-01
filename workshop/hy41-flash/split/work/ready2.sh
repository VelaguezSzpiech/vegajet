#!/bin/bash
# ready2.sh   modules for the engine: gate/up that leaves the halves (g5), down that reads them (x64r_, d5); then the simulator for gate/up with the halves compared, and format 23, 21, 18 of d5
cd /srv/dev/projects/hy41-flash/split/work; B=/srv/dev-bulk/builds/hy41/split8
O=$B/x64-g5 X="-DVJ_X64_WAVES=2" bash ../../light.sh bash $PWD/x64.sh hipgu "23 21 22 16 18"
O=$B/x64-d5 SFX=r X="-DVJ_X64_WAVES=2 -DVJ_X64_READY=1" bash ../../light.sh bash $PWD/x64.sh hip "23 21 18"
O=$B/x64-s5 X="-DVJ_X64_WAVES=2 -DVJ_X64_READY=1" bash ../../light.sh bash $PWD/x64.sh hip "23 21 18"
cp --update=none $B/x64-g4/mod/vj_hy41_gu_{row1,unit}* $B/x64/mod/vj_kfd_base.hsaco $B/x64-g5/mod/; cp --update=none $B/x64-w4/mod/vj_hy41_down_{row1,unit}* $B/x64/mod/vj_kfd_base.hsaco $B/x64-s5/mod/
for o in g5 s5; do (cd $B/x64-$o/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS); done
bash ../../light.sh bash $PWD/x64.sh probe; cp $B/x64/probegu $B/x64-g5/; cp $B/x64/probe $B/x64-s5/
(O=$B/x64-g5 PROBE=probegu X64_LANES=128 bash x64sim.sh g5 23 21 22 16 18 > x64-g5.out 2>&1) & (O=$B/x64-s5 X64_READY=1 bash x64sim.sh s5 23 21 18 > x64-s5.out 2>&1) & wait
