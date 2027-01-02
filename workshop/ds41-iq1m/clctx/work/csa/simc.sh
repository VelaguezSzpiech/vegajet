#!/bin/bash
# sim.sh NEW CASE... : cs./rows_card in the private copy of the simulator with the right bank_mask (lanes 4i..4i+3)
cd "$(dirname "$0")"; n=$1; shift; S=/srv/dev/projects/ds41-iq1m/sim-bankmask; SIM_WORKERS=${WK:-3} SIM_MEM_GB=4 taskset -c 0-8,12-20 $S/forecast ./rows_card ../mod/t1/vj_ds41_iq1m_csa_m6_f32.hsaco $n.hsaco "$@" 2>&1 | grep -v "^PASS real\|FORECAST" | cut -c1-190
