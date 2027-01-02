#!/bin/bash
# hard memory limit 5 GB, allowed processors, low priority
exec systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -19 "$@"
