#!/bin/bash
# the chained selection with the real kernels in the simulator, buffers of exact size: N ROWS KIND BATCHED [short]. "gaps" = accesses behind the end of a buffer
cd "$(dirname "$0")"; run() { SUMMARY=$PWD/sim/long_$1_$2_$3_$4${5:-}.json nice taskset -c 0-8,12-20 /srv/dev/projects/irongate/sim/forecast tmp/longp2 mod/u4 "$@" 2>&1 | grep -E "PASS|FAIL|launches|no kernel|rror|outside|behind" | cut -c1-200
python3 -c "import json,sys; d=json.load(open('sim/long_$1_$2_$3_$4${5:-}.json')); print('case $*: rc',d['rc'],'gaps',d['warnings'],'failed',d['failed']); [print('  ',k,v) for k,v in d['kernels'].items()]"; }
for a in "${@:-33001 1 0 1}"; do run $a; done
