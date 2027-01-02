#!/bin/bash
set -e
while [ ! -s start50.rc ]; do sleep 10; done
grep -qx 0 start50.rc
bash step50.sh values850 full_attn values_pairs VALUES_PAIRS 'q4: issue complete prefill value quartets in pairs'
bash step50.sh hc450 hc_ple hc_pair4 HC_PAIR4 'q4: request paired LDS tiles before four-row gate dots'
bash step50.sh router450 moe router_packed PACKED_PLAN 'q4: combine router winner stores and remove divergent winner updates'
bash step50.sh gdn450 lin_attn verify_lanes VERIFY_LANES 'q4: compute verification gates once per sequence wave'
bash step50.sh values450 full_attn values_check VALUES_CHECK 'q4: give two ordered value parts to each verification group'
