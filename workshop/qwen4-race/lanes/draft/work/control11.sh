#!/bin/bash
set -euo pipefail
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round11
export TMPDIR=${O%/round11}/tmp VJ_Q4_DRAFT_LOAD=1 VJ_Q4_DRAFT_MID=2 VJ_Q4_MTP_TAILS=1 VJ_Q4_VERIFY_WARM=1 ONE=1
for t in balance11 churn guard;do
 nice -n19 g++ -no-pie -std=c++20 -O1 -fsanitize=address,undefined -Iwork/mock -Isrc work/$t.cpp -o $O/$t
done
nice -n19 g++ -std=c++20 -O2 -Wall -Wextra -Isrc src/swarm-probe/draft.cpp -o $O/probe
for cap in 32 64 96;do
 export VJ_Q4_MAX_ROWS=$cap
 nice -n19 $O/probe
 for b in 28 29 30;do
  export VJ_Q4_DRAFT_BALANCE=$b VJ_Q4_DRAFT_AHEAD=2
  VJ_Q4_DRAFT_TRIAL=1 nice -n19 $O/balance11
  VJ_Q4_DRAFT_TRIAL=1 nice -n19 $O/churn
  nice -n19 $O/guard
 done
done
echo 'PASS 3 balance widths x 3 startup caps: greedy, fallback and churn'
