#!/bin/bash
# memguard.sh MIN_GIB COMMAND...   Runs COMMAND and ends it as soon as less than MIN_GIB of RAM are available (agreed with the DeepSeek team: 20 for full loads). Exit 9 then.
m=$1; shift; a(){ awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
[ "$(a)" -ge "$m" ] || { echo "memguard: only $(a) GiB available, $m needed: not started"; exit 9; }
"$@" & p=$!; trap 'kill -TERM $p 2>/dev/null' TERM INT
while kill -0 $p 2>/dev/null; do
  v=$(a); if [ "$v" -lt "$m" ]; then echo "memguard: $v GiB available, below $m: ending the run"; kill -TERM $p; for i in $(seq 20); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; kill -KILL $p 2>/dev/null; wait $p; exit 9; fi
  sleep 0.5
done
wait $p
