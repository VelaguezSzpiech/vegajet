#!/bin/bash
# norm.sh NAME "SENTENCE": V5 normal reference. Retry admission only, not a failed payload.
set -u
cd "$(dirname "$0")" || exit 1
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
for i in $(seq 1 300); do
    name=${1}_$i
    VJ_LANE=clload ../../card.sh -m 'exact: normal-load reference for shared-weight logits comparison' -d "$2" -c 0,1,2 -t 240 "$name" -- env VJ_IQ_VERIFY_FLOW=1 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=11 VJ_IQ_EXACT=1 "$PWD/b/V5/iq" --no-fallback --verify-sweep "$M" "$PWD/../../iq1s/work/place/S302.place" "$PWD/b/V5/mod" "$PWD/../../main/work/t26/in26/fit-code.in" 16
    rc=$?
    if [[ -e cards/$name.log || ($rc != 3 && $rc != 5) ]]; then exit "$rc"; fi
    sleep 30
done
exit 1
