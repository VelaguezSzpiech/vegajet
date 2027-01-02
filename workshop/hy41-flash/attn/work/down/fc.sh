#!/bin/bash
# fc.sh NAME ARM... : forecast table only
timeout ${T:-900} ./sim.sh "$@" > $1.log 2>&1; grep "FAIL\|PASS\|sets_\|row1_\|ready_\|TOTAL\|SIMUL" $1.log | grep -v manifest | sort -u | cut -c1-140
