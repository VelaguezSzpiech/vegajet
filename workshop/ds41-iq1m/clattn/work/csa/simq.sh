#!/bin/bash
# simq.sh NEW [CASE]: one short case, one worker, about ten seconds. Does not wait for three-card runs (the rule there is for long simulations;
# this is less load than the three build threads a lane may use). Everything longer goes through sim.sh, which waits.
. "$(dirname "$0")/../env.sh"; n=$1; shift; [ $# = 0 ] && set -- 24,512,1200,0.05
timeout 100 $R SIM_WORKERS=1 SIM_NOPAUSE=1 $F $W/csa/probe $CM/mod/m10/vj_ds41_iq1m_csa_m6_f32.hsaco $W/csa/$n.hsaco "$@" 2>&1 | grep -v real=
