#!/bin/bash
# lim.sh CMD...: 5 GB memory limit, general cores, low priority
exec systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 "$@"
