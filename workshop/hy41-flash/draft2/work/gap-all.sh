#!/bin/bash
# gap-all.sh   build, queue test, then the replays: base | @soon | base; read failure at layer 1 and at layer 11; several cases over position 2048 with a larger context
W=/srv/dev/projects/hy41-flash/draft2/work; H=/srv/dev/projects/hy41-flash/heavy.sh; O=/srv/dev-bulk/builds/hy41/draft2/eng14; G=/srv/dev/projects/hy41-flash/ref/work/golden; export LONG=1
$H bash $W/gap-build.sh > $W/gap-build.log 2>&1; [ "$(tail -1 $W/gap-build.log)" = rc=0 ] || { echo "BUILD FAILED"; exit 1; }
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines; T=@mix@query@last@trips
$H bash $W/gap-replay.sh > $W/gap-replay.log 2>&1
N=1 FAIL_ROWS_AT=100 LISTS=$O/pack-base137.txt ARMS=$C@site@ahead@two$T@soon $H bash $W/gap-replay.sh > $W/gap-fail1.log 2>&1       # layer 1 from the drives
N=2 FAIL_ROWS_AT=100 LISTS=$O/pack-base137.txt ARMS=$C@site@ahead@two@ram$T@soon $H bash $W/gap-replay.sh > $W/gap-fail2.log 2>&1   # layer 1 from RAM, layer 11 fails
N=3 CTX=8192 LISTS=$O/pack-base137.txt,$O/pack-base137.txt ARMS=$C@site@ahead@two@ram$T@soon,$C@site2@ahead@two@ram$T CASES="--case long:/srv/dev/projects/hy41-flash/pq2/work/long1920.i32:200: --case en:$G/en.i32:192: --case tool:$G/tool.i32:192:" $H bash $W/gap-replay.sh > $W/gap-ctx.log 2>&1
