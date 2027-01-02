#!/bin/bash
set -eu
until test -s start45.rc; do sleep 8; done
grep -qx 0 start45.rc
bash step42.sh slots45 '^vj_q4_slots_full_' 'q4: issue both raw slot tiles with unmasked loads and safe padding' VJ_Q4_OLD_MASKED_SLOTS=1
bash step42.sh gdn45 '^vj_q4_gdn_stage_gate$' 'q4: stage GDN gate and norm in idle convolution waves' VJ_Q4_OLD_GDN_GATE=1
bash step42.sh down45 '^vj_q4_hc_down_stripe$' 'q4: retain one raw down stripe per wave and exchange only the other' VJ_Q4_OLD_DOWN_STRIPE=1
bash step42.sh up45 '^vj_q4_up_first_' 'q4: lead the raw expert grid with the wider independent shared slot' VJ_Q4_OLD_UP_ORDER=1
