#!/bin/bash
# proof.sh NAME: all bit cases, NaN cases and the two forecasts for mod/a2 (published simulator, pausing path)
. "$(dirname "$0")/../env.sh"; cd $W/csa; N=$W/mod/a2/vj_ds41_iq1m_csa_quad_f32.hsaco; O=$CM/mod/m14/vj_ds41_iq1m_csa_m6_f32.hsaco; P=$W/csa/proof
$R SUMMARY=$P/sim-h24.json $F $W/csa/probe $O $N 24,512,1200,0.05 > $P/sim-h24.log 2>&1; echo h24 $?
$R SUMMARY=$P/sim-h16.json $F $W/csa/probe $O $N 16,512,1200,0.05 > $P/sim-h16.log 2>&1; echo h16 $?
$R $F $W/csa/probe $O $N 24,512,1200,0.05 24,512,1200,0.3 16,512,1200,1 24,512,900000,0.3 16,300,1000,0.05 24,300,1000,0.3 24,37,129,0.3 24,0,1200,0.05 24,1,0,0.05 24,511,127,1 16,31,63,1 24,33,5,0.05 24,2,140,0.3 > $P/cpu.log 2>&1; echo cpu $?
bash nan.sh ../mod/a2/vj_ds41_iq1m_csa_quad_f32 > $P/nan.log 2>&1; cat $P/nan.log >> $P/cpu.log
