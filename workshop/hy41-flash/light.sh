#!/bin/bash
# light.sh COMMAND...   Small compiles and tests, at most 480 MiB each (killed at the limit: use heavy.sh then).
# LIGHT_SLOTS (a number, 1 to 3) says how many run at once; heavy.sh runs beside them. All together sit in hy41.slice, at most 2.4 GiB.
# Starts nothing while less than 20 GiB of RAM are available (agreed with the DeepSeek team).
R=/srv/dev/projects/hy41-flash
while :; do
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); n=$(cat $R/LIGHT_SLOTS 2>/dev/null); [[ $n =~ ^[123]$ ]] || n=1
  if [ "$a" -ge 20 ]; then for s in $(seq 1 $n); do
    f=$R/.light.lock; [ $s = 1 ] || f=$R/.light$s.lock
    exec 9>>$f; flock -n 9 && { systemd-run --user --scope -q --collect --slice=hy41.slice -p MemoryMax=480M -p MemorySwapMax=0 nice -n 15 ionice -c3 taskset -c 0-8,12-20 "$@" 9>&-; exit $?; }
  done; fi; sleep 1
done
