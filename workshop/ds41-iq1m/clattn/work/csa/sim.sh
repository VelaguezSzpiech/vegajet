#!/bin/bash
# sim.sh NEW CASE...  old kernel of mod/m10 against NEW.hsaco
. "$(dirname "$0")/../env.sh"; n=$1; shift; [ $# = 0 ] && set -- 24,512,1200,0.05
$R SUMMARY=$W/csa/$n.json $F $W/csa/probe $CM/mod/m10/vj_ds41_iq1m_csa_m6_f32.hsaco $W/csa/$n.hsaco "$@" 2>&1 | grep -v real=
