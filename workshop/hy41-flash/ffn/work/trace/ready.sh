#!/bin/bash
# ready.sh [step ...]   CPU preparation of the trace: modules and engine, dry runs with the launch lists of every way (lists/WAY.txt), one replay a way
W=$(cd "$(dirname "$0")" && pwd); cd $W; O=/srv/dev-bulk/builds/hy41/ffn/engine_trace2; mkdir -p lists; export EXPECT=replay LANE=heavy; unset VJ_REAL_READS; [ $# -gt 0 ] || set -- build dry replay
for s in "$@"; do case $s in
build) ./build_engine.sh mod engine > build.log 2>&1; tail -1 build.log;;
dry) : > dry.log; for w in fullwide attsmall bundle; do WAY=$w DRY='64 trace' ./build_engine.sh dryarms >> dry.log 2>&1; mv $O/dump-dry/trace.txt lists/$w.txt; echo "$w: $(wc -l < lists/$w.txt) launches"; done; echo "dry PASS $(grep -c 'DRY PASS' dry.log) of 3";;
replay) : > replay.log; for w in attsmall bundle; do WAY=$w PAUSE=0.2 TRACEAT=0:128,256:64 TRACETEXT=/srv/dev/projects/hy41-flash/prefill/work/long384.i32 REPLAYS='64 trace' ./build_engine.sh replay >> replay.log 2>&1; mv $O/dump-dry/trace.txt $O/replay-$w.txt; done; grep -E '^(rc|==|FATAL)' replay.log;;
esac; done; echo READY-DONE
