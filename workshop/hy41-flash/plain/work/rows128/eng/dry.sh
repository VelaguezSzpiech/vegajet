#!/bin/bash
# dry.sh   launch lists of the runs, all addresses, limits; writes dry.log
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain/engine_rows1; . $W/engine_args.sh; cd $W; T=$O/dump-dry; mkdir -p $T
d() { local n=$1; shift; echo "== dry $n"; $R/light.sh timeout 58 $O/hy41_prefill_engine --dry "$@" 2>&1 | grep -v "^EXPERTS layer"; echo "rc=${PIPESTATUS[0]}"; }
{ export PAUSE=12; ARMTOK=1920 engine_args 64 arms $T --arm-list same8,rows128; d arms "${A[@]}"
ARMTOK=1920 engine_args 64 arms $T --arm-list exact64,sites2,same8; d "arms of same1920a" "${A[@]}"
ARMTOK=1920 engine_args 64 arms $T; Z=(); for ((i=0;i<${#A[@]};i++)); do [ "${A[i]}" != --repeat ] && Z+=("${A[i]}") || i=$((i+1)); done
d "ends 1 to 127 and the whole text" "${Z[@]}" --rows128 --decode-after 2 --ends 0:127; } > dry.log 2>&1; grep -E "^==|^rc|FATAL|PASS|ROWS128|PIECES" dry.log | cut -c1-420 | sort -u | head -60
