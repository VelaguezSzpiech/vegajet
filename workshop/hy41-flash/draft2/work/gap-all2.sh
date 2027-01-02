#!/bin/bash
# build, timing replay, checked replay, read failures at layer 1 (drives) and layer 11 (RAM), several cases over position 2048 with a larger context
cd /srv/dev/projects/hy41-flash/draft2/work; export LONG=1; H=/srv/dev/projects/hy41-flash/heavy.sh; G=/srv/dev/projects/hy41-flash/ref/work/golden
$H bash gap-build.sh > gap-build.log 2>&1; [ "$(tail -1 gap-build.log)" = rc=0 ] || { echo BUILD FAILED; tail -5 gap-build.log; exit 1; }
$H bash gap-replay.sh > gap-time.log 2>&1
CHK=1 $H bash gap-replay.sh > gap-replay.log 2>&1
CHK=1 N=1 ONE= RAM= FAIL_ROWS_AT=100 $H bash gap-replay.sh > gap-fail1.log 2>&1
CHK=1 N=2 ONE= FAIL_ROWS_AT=100 $H bash gap-replay.sh > gap-fail2.log 2>&1
CHK=1 N=3 CTX=8192 CASES="--case long:/srv/dev/projects/hy41-flash/pq2/work/long1920.i32:200: --case en:$G/en.i32:192: --case tool:$G/tool.i32:192:" $H bash gap-replay.sh > gap-ctx.log 2>&1
echo ALL DONE; tail -qn1 gap-time.log gap-replay.log gap-fail1.log gap-fail2.log gap-ctx.log
