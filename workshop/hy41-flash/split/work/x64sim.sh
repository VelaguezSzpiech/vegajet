#!/bin/bash
# x64sim.sh TAG FMT...   simulator, old kernel and x64 in one program, bits compared; summary files beside the logs
cd /srv/dev/projects/hy41-flash/split/work; O=${O:-/srv/dev-bulk/builds/hy41/split8/x64}; T=$1; shift
for f in "$@"; do (SUMMARY=$PWD/x64-$T-$f.json REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 bash ../../sim.sh timeout 900 /srv/dev/projects/irongate/sim/forecast $O/${PROBE:-probe} ${M:-$O/mod} --only $f > x64-$T-$f.log 2>&1) & done; wait
grep -hE "^BITS|FAIL|vj_hy41|rc=|version" $(for f in "$@"; do echo x64-$T-$f.log; done) | grep -v manifest
