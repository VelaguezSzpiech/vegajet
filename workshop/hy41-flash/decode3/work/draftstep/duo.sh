#!/bin/bash
# duo.sh   everything for the joined launches: gates + engine, whole step on the CPU, simulator, replay
cd /srv/dev/projects/hy41-flash/decode3/work/draftstep; B=/srv/dev-bulk/builds/hy41/decode3; A=best6+s4+r3+normv+normf+headp+q8+hs
../../../heavy.sh ./ebuild.sh > ebuild.log 2>&1; echo "ebuild rc=$?"; grep -m3 "error" ebuild.log
../../../light.sh ./tbuild.sh sim real 2>&1 | grep "error\|built"
(cd $B/dsite/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -Lc %s $f) $f"; done > SHA256SUMS)
for c in 1 0; do for k in start qa_append bound_conf; do SIM_WORKERS=1 timeout 700 ../../../sim.sh timeout 600 /srv/dev/projects/irongate/sim-3d90b9a1ce3b/forecast $B/dsite/simstep $B/dsite/mod $B/draftstep/p32.dfin $A+site+duo $c vj_hy41_draft_$k > duo-sim-$k-$c.log 2>&1; grep -h "^vj_hy41\|FAIL\|FATAL" duo-sim-$k-$c.log | cut -c1-120; done; done
RUN=../../../heavy.sh ./real.sh $A+site+duo duo
{ cat ../../../draft2/work/check/index26.txt; echo "vj_hy41_draft_site.hsaco vj_hy41_draft_site 120 120"; for x in "start 168" "qa_append 88" "bound_conf 112" "results 72"; do set -- $x; echo "vj_hy41_draft_duo.hsaco vj_hy41_draft_$1 $2 $2"; done; } > index.txt
sed -i 's#^\(.*\)cp -fL $B/dsite/mod/vj_hy41_draft_site.hsaco#\1cp -fL $B/dsite/mod/vj_hy41_draft_{site,duo}.hsaco#' replay.sh
. ./arms.sh; J=${S/8hs/8hsj}; MODINDEX=$PWD/index.txt ./replay.sh duo "$P,$T,$J,$J@dmri" > replay-duo.out 2>&1; grep -a "address check\|FATAL\|rc=\|FAIL" replay-duo.log | cut -c1-200; echo "duo done"
