#!/bin/bash
# next-texts.sh PID   waits (at most 2 h) until the running reference ends, evaluates draft_tool, then runs and evaluates draft_de. One text at a time.
cd "$(dirname "$(readlink -f "$0")")"; T=/srv/dev-bulk/builds/hy41/ffn/golden/new; G=/srv/dev/projects/hy41-flash/ref/work/golden; S=/srv/dev/projects/hy41-flash/sim.sh; P=/srv/dev/opt/faster-whisper/bin/python3
for i in $(seq 720); do kill -0 $1 2>/dev/null || break; sleep 10; done; kill -0 $1 2>/dev/null && { echo "still running after 2 h, nothing started"; exit 1; }
ev() { $S timeout 600 $P -B ../../../ref/src/tools/hy41_draft_npy.py $T/$1.hyg $T/$1 && $S timeout 2400 $P -B accept_small.py $T/$1 $PWD/accept-$1.npz; echo "$1 evaluated rc $?"; }
grep -qa "^draft_tool: done" $T/*.log && ev draft_tool || echo "draft_tool is not complete"
unset HY_KNOWN; ./refrun.sh $T 64 draft_de:$G/de.i32:200:all > $T/draft_de.log 2>&1; echo "draft_de rc $?"
grep -qa "^draft_de: done" $T/draft_de.log && ev draft_de; echo NEXT-TEXTS DONE
