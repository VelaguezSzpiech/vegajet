#!/bin/bash
# cpuwatch.sh OUT: once per second the allowed processors and the processor of every busy thread of the iq program, until it has ended.
for i in $(seq 1 3600); do p=$(for q in $(pgrep -u "$(id -u)" -f 'verify-sweep'); do case $(readlink /proc/$q/exe) in */r30/iq|*vj_holder*) echo $q;; esac; done | head -1)
 if [ -n "$p" ]; then seen=1; echo "$(date +%T) $(readlink /proc/$p/exe) load $(cut -d' ' -f1 /proc/loadavg) allowed $(awk '/Cpus_allowed_list/{print $2}' /proc/$p/status) cpus $(ps -L -o psr=,pcpu= -p $p | awk '$2>5{printf "%s ",$1}')"
 elif [ -n "$seen" ]; then break; fi; sleep 1; done > "$1"
