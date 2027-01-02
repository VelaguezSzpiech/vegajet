#!/bin/bash
# cnt.sh NEW [CASE]: counters from the published simulator
. "$(dirname "$0")/../env.sh"; $R SIM_WORKERS=1 SIM_NOPAUSE=1 python3 $W/csa/stalls.py $W/csa/probe $CM/mod/m10/vj_ds41_iq1m_csa_m6_f32.hsaco $W/csa/$1.hsaco ${2:-24,512,1200,0.05} 2>&1 | grep "COUNTERS\|Error\|FAILED" | sed "s/^/$1 /"
