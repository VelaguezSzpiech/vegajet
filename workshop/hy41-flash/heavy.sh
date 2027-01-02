#!/bin/bash
# heavy.sh COMMAND...   Compiles, tests and CPU model runs that need more than 480 MiB: three at a time for all lanes (third slot since 2026-12-26 13:55, .heavy4.lock), at most 1.5 GiB each (page cache of mapped files is reclaimed).
# Starts nothing while less than 20 GiB of RAM are available (agreed with the DeepSeek team).
# Two slots since 2026-12-25 10:45: a run of hours (CPU reference) must not hold up all compiles. Runs over 10 minutes: LONG=1 heavy.sh ..., they only take slot 1.
# A newcomer first waits 3 s: those already waiting look every second and go first. Without it a loop of short jobs kept its slot for good (2026-12-26, a dry run waited 26 minutes).
R=/srv/dev/projects/hy41-flash; said=; sleep 3
while :; do
  if [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 20 ]; then for f in .heavy2.lock ${LONG:+-} .heavy3.lock .heavy4.lock; do
    [ "$f" = - ] && break
    exec 9>>$R/$f; flock -n 9 && { systemd-run --user --scope -q --collect --slice=hy41.slice -p MemoryMax=${MEM:-1536M} -p MemorySwapMax=0 nice -n 15 ionice -c3 taskset -c 0-8,12-20 "$@" 9>&-; exit $?; }
  done; fi
  [ -n "$said" ] || { echo "heavy.sh: waiting for a free slot or memory" >&2; said=1; }; sleep 1
done
