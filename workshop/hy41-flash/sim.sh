#!/bin/bash
# sim.sh COMMAND...   Simulations, evaluations and longer CPU tests (over 60 s), at most 700 MiB each, three at once, beside light.sh (compiles, short tests) and heavy.sh.
# Starts nothing while less than 20 GiB of RAM are available (agreed with the DeepSeek team). Always give the command its own time limit (timeout).
R=/srv/dev/projects/hy41-flash
while :; do
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$a" -ge 20 ]; then for s in 1 2 3; do
    exec 9>>$R/.sim$s.lock; flock -n 9 && { systemd-run --user --scope -q --collect --slice=hy41.slice -p MemoryMax=700M -p MemorySwapMax=0 nice -n 17 ionice -c3 taskset -c 0-8,12-20 "$@" 9>&-; exit $?; }
  done; fi; sleep 1
done
