#!/bin/bash
# core-chain.sh: attention core without me: compile, trips to the memory, CPU values, probe, forecasts with timeline (base and new), shared simulator, address proof of the index scan
cd /srv/dev/projects/hy41-flash/attn/work; T=/tmp/claude-1000/s/575465957431/scratchpad; O=/srv/dev-bulk/builds/hy41/attn
while pgrep -f "build.sh lin$" >/dev/null; do sleep 3; done
s() { local n=$1; shift; "$@" > core-$n.log 2>&1; echo "$(date +%T) $n rc=$?"; }
rm -f $T/new*.txt $T/old*.txt
s kernel timeout 900 ../../light.sh ./build.sh lin; ./loads.sh $O/vj_hy41_lin.isa vj_hy41_lin_beside
s cpu env LIMIT=900 timeout 1500 ../../light.sh ./lin.sh cpu; tail -1 core-cpu.log
s build timeout 900 ../../light.sh ./lin.sh build
for p in 1200 14; do s sim-$p env TIMELINE=$T/new$p.txt POS=$p timeout 2400 ../../sim.sh ./lin6.sh sim core$p; grep MEASURED core-sim-$p.log; done
s old timeout 2400 ../../sim.sh ./core-old.sh; grep MEASURED core-old.log
s shared-1200 env POS=1200 timeout 2400 ../../sim.sh ./lin-shared.sh sim shared1200; grep MEASURED core-shared-1200.log
s scanaddr timeout 2400 ../../sim.sh ./scan-addr.sh; cat core-scanaddr.log
echo CHAIN DONE
