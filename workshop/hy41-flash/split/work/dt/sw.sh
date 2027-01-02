#!/bin/bash
# sw.sh NAME WAVES KS -Dflags: build and simulate in one place, short
cd /srv/dev/projects/hy41-flash/split/work/dt; n=$1 w=$2 k=$3; shift 3; ./b.sh $n "$@" 2>&1 | grep -E "^$n|error" | head -5; timeout 900 python3 -B new.py $n $w $k | grep -v "   old"
