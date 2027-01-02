#!/bin/bash
set -eu
until grep -q 'READY .* hc67 PASS' NOTES.md; do
 if ! ps -p 317966 -o stat= | grep -q '^[^Z]'; then exit 1; fi
 sleep 5
done
bash run67.sh ar67 hc_ple VJ_Q4_OLD_AR_ROW=1 'Share compact tagged exchange results across HC streams for short checks' ar_row
bash run67.sh down67 gemv VJ_Q4_OLD_DOWN_TRIPLES=1 'Reuse HC down weights across exact triples and short second stages' down_three down_five down_six
bash run67.sh head67 kquant VJ_Q4_OLD_SHORT_HEAD=1 'Skip padded vocabulary dots in two, three, five and six row checks' head_two head_three head_five head_six
bash run67.sh router67 moe VJ_Q4_OLD_ROUTER_DUAL=1 'Share F32 activations between two experts in the short-check router and planner' router_dual
bash run67.sh up67 moe_grp VJ_Q4_OLD_UP_CHECK8=1 'Share each activation across eight gate and up pairs on four-row checks' prefill_up_q4k prefill_up_q5k
bash run67.sh dn67 moe_grp VJ_Q4_OLD_DN_PLAN=1 'Request short-check expert descriptors in parallel with their task count' dn_plan_q5k dn_plan_q6k
