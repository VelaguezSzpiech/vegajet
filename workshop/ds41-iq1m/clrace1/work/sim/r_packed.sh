#!/bin/bash
cd "$(dirname "$0")"
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 SIM_MEM_GB=4 SUMMARY=$PWD/${O:-cut}.json taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/probe_d /srv/dev/projects/ds41-iq1m/clmega/work/mod/m14 $PWD/router7.bin /srv/dev/projects/ds41-iq1m/dsdense/work/realw/q_b_r0_packed.bin 2>&1 | cut -c1-200
