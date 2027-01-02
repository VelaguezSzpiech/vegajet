#!/bin/bash
# goldenrun.sh COMMAND...   Reference runs beside the builds, not in the heavy slot: they need under 200 MiB of their own memory, the rest is page cache.
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 20 ]; do sleep 5; done
systemd-run --user --scope -q --collect --slice=hy41.slice -p MemoryMax=700M -p MemorySwapMax=0 nice -n 19 ionice -c3 "$@"
