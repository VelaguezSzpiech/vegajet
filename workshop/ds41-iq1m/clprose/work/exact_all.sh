#!/bin/bash
# one after the other, each under its own memory limit; exit code goes into the log
cd /srv/dev/projects/ds41-iq1m/clprose/work
run() { systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n 19 taskset -c 0-8,12-20 env OPENBLAS_NUM_THREADS=8 timeout 1500 python3 "${@:2}" > "$1" 2>&1; echo "exit $?" >> "$1"; }
run exact.40.log exact.py survey/s6.inner.code1.40 40
run amplify.log amplify.py
run exact.24.log exact.py survey/s6.inner.code1.24 24
run exact.13.log exact.py survey/s6.inner.code1.13 13
