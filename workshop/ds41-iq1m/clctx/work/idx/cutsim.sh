#!/bin/bash
# cutsim.sh CUT CASE... : cut_card in the simulator with the right bank_mask
export HIGH=${HIGH-0x80000000}; cd "$(dirname "$0")"; n=$1; shift; M=../mod/r4; SIM_WORKERS=${WK:-4} SIM_MEM_GB=${MEM_GB:-12} taskset -c 0-8,12-20 /srv/dev/projects/ds41-iq1m/sim-bankmask/forecast ./cut_card $M/vj_ds41_iq1m_wave_score_m6.hsaco $M/vj_ds41_iq1m_cut_merge.hsaco $M/vj_ds41_iq1m_idx_scan.hsaco $n.hsaco "$@" 2>&1 | cut -c1-190  # HIGH: bit 31 of the low half of every buffer address is set
