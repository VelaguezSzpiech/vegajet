#!/bin/bash
# addr.sh split LAYERS | site   Address proof on the simulator: exact buffers between holes, end and start, plain and log copies. HY41_SHORT=N: counter-test.
O=/srv/dev-bulk/builds/hy41/split7; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; F="timeout 400 taskset -c 0-8,12-20 /srv/dev/projects/irongate/sim/forecast"; export SIM_WORKERS=4
for e in ${EDGES:-end start}; do for log in ${LOGS:-0 1}; do export HY41_EDGE=$e; unset HY41_LOG; a=; [ $log = 0 ] || { export HY41_LOG=1; a=log; }
if [ $1 = split ]; then $F $O/split_probe $O/mod $M /srv/dev-bulk/builds/hy41/split2/inputs.f32 $2; else $F $O/site_line_probe $O/mod $a; fi > ${ADDR_OUT:=$(mktemp $O/addr.XXXX)} 2>&1; r=$?
echo "$* edge $e log $log rc $r: $(grep -aE "^PASS|FAIL|outside" ${ADDR_OUT:=$(mktemp $O/addr.XXXX)} | head -3 | cut -c1-230 | tr '\n' '|')"; done; done
