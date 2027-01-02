#!/bin/bash
# bg.sh LOG CMD...: detached with limits; survives a pause of the quiet helper; last line of LOG is "rc=N"
cd "$(dirname "$0")"; L=$1; shift
setsid nohup bash -c 'set +m; L=$1; shift; systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 "$@" >"$L" 2>&1; echo "rc=$?" >>"$L"' _ "$L" "$@" >/dev/null 2>&1 </dev/null &
