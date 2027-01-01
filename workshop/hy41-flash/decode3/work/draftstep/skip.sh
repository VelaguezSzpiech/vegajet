#!/bin/bash
# skip.sh   everything for skipped draft slots: modules, engine, whole step on the CPU at both positions, simulator, replay with skips after 1, 2 and 3, and with lies
cd /srv/dev/projects/hy41-flash/decode3/work/draftstep; B=/srv/dev-bulk/builds/hy41/decode3; A=best6+s4+r3+normv+normf+headp+q8+hs+site+duo+skip
../../../light.sh ./kbuild.sh skip duo 2>&1 | grep "error\|FAIL\|PASS"; for m in skip duo; do python3 -B $B/w-early/tools/hy41_hazard_check.py $B/dsite/mod/vj_hy41_draft_$m.hsaco | tail -1; done
../../../heavy.sh ./ebuild.sh > ebuild.log 2>&1; echo "ebuild rc=$?"; grep -m3 "error" ebuild.log
../../../light.sh ./tbuild.sh sim real 2>&1 | grep "error\|built"
(cd $B/dsite/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -Lc %s $f) $f"; done > SHA256SUMS)
RUN=../../../heavy.sh ./real.sh $A skip; grep -h SKIP real-{short,long}-skip.log
for k in bound_stop q8w16_s hs_pick_s ar_cell_s pick_cell_s; do timeout 700 ../../../sim.sh timeout 600 /srv/dev/projects/irongate/sim-3d90b9a1ce3b/forecast $B/dsite/simstep $B/dsite/mod $B/draftstep/p32.dfin $A 1 vj_hy41_draft_$k > skip-sim-$k.log 2>&1; grep -h "^vj_hy41\|FAIL\|FATAL" skip-sim-$k.log | cut -c1-120; done
/srv/ai/toolchains/therock-7.12/lib/llvm/bin/llvm-readobj --notes $B/dsite/mod/vj_hy41_draft_skip.hsaco | python3 -c "
import re,sys
t=sys.stdin.read(); L=[l for l in open('index.txt') if 'draft_skip' not in l]
for k in t.split('.kernarg_segment_size:')[1:]:
    n=int(k.split()[0]); m=re.search(r'\.name: +(vj_\w+)',k); L.append('vj_hy41_draft_skip.hsaco %s %d %d\n'%(m.group(1),n,n))
open('index.txt','w').writelines(L)"; tail -5 index.txt
. ./arms.sh; K=${S/8hs/8hsjk}; export MODINDEX=$PWD/index.txt; STEPS=400 ./replay.sh skip "$P,$T,$K,$K@dmri" > replay-skip.out 2>&1; grep -a "address check\|FATAL\|FAKE skip\|MEASURED SKIP\|^rc=\|FAIL" replay-skip.log | cut -c1-60,400-900
for x in t u c a; do SKIP_LIE=$x STEPS=400 ./replay.sh lie$x "$P,$K" > replay-lie$x.out 2>&1; echo "lie $x: $(grep -a "FATAL\|^rc=" replay-lie$x.log | tr "\n" " " | cut -c1-200)"; done
echo "skip done"
