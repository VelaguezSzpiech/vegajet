#!/bin/bash
# Speed table 30, 16, 8, 4 chats at 118K: old, everything exact, plus split sums (quality test passed), old again. What runs: table_run.sh
D=/srv/dev/projects/qwen4-race/swarm; T=$D/log/table1
$D/../lanes/bin/gpuq run --exclusive --wait 7200 --max-sec 1100 --stop-on-disconnect --purpose qwen4-table --desc "Speed table for 4, 8, 16 and 30 chats of 118,000 tokens with all finished improvements" -- bash $D/table_run.sh > $T.log 2>&1; echo "rc $?"
grep -E 'card .*free|PINNED|RESULT|EXACT|differs' $T.log | cut -c1-260; tail -n2 $T.log | cut -c1-250
