#!/bin/bash
# nan.sh NEW: NaN codes at several places; csa_m1 and the new kernel must have NaN at the same places
. "$(dirname "$0")/../env.sh"; for z in 5,0,0x7f 5,511,0xff 90,263,0x7f -1,130,0xff -1,7,0x7f 5,515,0xff 5,9,0x7e -9,260,0x7f -40,256,0xff; do
timeout 200 $R SIM_WORKERS=1 SIM_NOPAUSE=1 NANS=$z $F $W/csa/probe $CM/mod/m10/vj_ds41_iq1m_csa_m6_f32.hsaco $W/csa/$1.hsaco ${2:-4,40,1200,0.05} 2>&1 | grep "NANS\|FAIL\|WARN\|rror"; done
