#!/bin/bash
set -eu
while [ ! -s chain42.rc ]; do sleep 10; done
grep -qx 0 chain42.rc
bash step37.sh down842 '^vj_q4_hc_down_quad8$' 'q4: halve prefill mix-down barriers by staging four activation rows' VJ_Q4_OLD_DOWN8=1
bash step37.sh gdn842 '^vj_q4_gdn_gates$' 'q4: carry the next gate inputs instead of two K vectors across GDN steps' VJ_Q4_OLD_GDN_BATCH=1
bash step37.sh router842 '^vj_q4_router_logits_pair8$' 'q4: reuse each activation across two F32 experts in eight-row routing' VJ_Q4_OLD_ROUTER8=1
