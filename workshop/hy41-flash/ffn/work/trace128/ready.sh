#!/bin/bash
# ready.sh [step ...]   CPU preparation of the trace with 128 rows: modules and engine, dry runs with the launch lists of way 31 (and of way 26 as a control), one replay
W=$(cd "$(dirname "$0")" && pwd); cd $W; O=/srv/dev-bulk/builds/hy41/ffn/engine_trace3; mkdir -p lists; export EXPECT=replay LANE=heavy; unset VJ_REAL_READS; [ $# -gt 0 ] || set -- build dry replay
for s in "$@"; do case $s in
build) ./build_engine.sh mod engine > build.log 2>&1; tail -1 build.log;;
dry) : > dry.log; for w in bundle rows128all; do WAY=$w DRY='64 trace' ./build_engine.sh dryarms >> dry.log 2>&1; mv $O/dump-dry/trace.txt lists/$w.txt; echo "$w: $(wc -l < lists/$w.txt) launches"; done; echo "dry PASS $(grep -c 'DRY PASS' dry.log) of 2";;
replay) WAY=rows128all PAUSE=0.2 TRACEAT=0:128,256:128 TRACETEXT=/srv/dev/projects/hy41-flash/prefill/work/long384.i32 REPLAYS='64 trace' ./build_engine.sh replay > replay.log 2>&1; mv $O/dump-dry/trace.txt $O/replay-rows128all.txt; grep -E '^(rc|==|FATAL)' replay.log;;
esac; done; echo READY-DONE
