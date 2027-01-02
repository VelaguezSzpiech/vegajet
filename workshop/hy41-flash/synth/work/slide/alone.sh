#!/bin/bash
# alone.sh COMMAND...   Inside the card slot, directly before the load: needs both heavy.sh slots (kept to the end, so no build runs beside it) and 32.3 GiB of available RAM. Otherwise it ends before any program starts.
R=/srv/dev/projects/hy41-flash
exec 7>>$R/.heavy2.lock 8>>$R/.heavy3.lock
flock -w 20 7 && flock -w 10 8 || { echo "NOT STARTED: a heavy.sh job runs"; exit 9; }
a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); echo "available RAM $a MiB"; [ $a -ge 33076 ] || { echo "NOT STARTED: 33076 MiB needed"; exit 9; }
uptime; exec "$@"
