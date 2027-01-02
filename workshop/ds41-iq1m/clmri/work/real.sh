#!/bin/bash
# Cold greedy trace only. Run after approval and CPU/object gates; no speed grading.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
W=$R/clmri/work; B=$1 N=$2; shift 2
: "${VJ_DESC:?describe the decision this trace makes}"
args=(VJ_IQ_VERIFY_FLOW=1 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=11 VJ_IQ_EXACT=1 VJ_IQ_GREEDY=40 VJ_IQ_GREEDY_ALSO=1200 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH="$R/cldraft/src/tests/data/engram_hash_tables.bin")
for arg; do
  case $arg in
    VJ_IQ_GREEDY=[1-9]|VJ_IQ_GREEDY=[1-9][0-9]) args+=("$arg");;
    *) echo "Refused trace override: only VJ_IQ_GREEDY=1..99 allowed; position 1200 requires 45 s pause" >&2; exit 2;;
  esac
done
input=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf "${PLACE:-$R/iq1s/work/place/S315.place}" "$R/main/work/step/ov_26c75802/mod" "$R/main/work/t26/in26/fit-code.in" 16)
# The greedy diagnostic rebuilds both prefixes. Sweep the short one first,
# otherwise it would prefill 1200 twice (four 45 s rests plus load >300 s).
iq=$W/step/$B/iq
[[ -s ${input[2]}/vj_kfd_base.hsaco ]] || { echo 'Missing vj_kfd_base.hsaco'; exit 2; }
for pos in 16 1200; do
  env "${args[@]}" "$iq" --no-fallback --dry "${input[@]:0:4}" "$pos"
done
if [[ ${DRY_ONLY:-0} == 1 ]]; then
  exec python3 -I "$R/preflight.py" env "${args[@]}" "$iq" --no-fallback --verify-sweep "${input[@]}"
fi
VJ_LANE=clmri "$R/card.sh" -m 'trace: attribute cold expert waits and disk reads in new text, no placement speed claim' -c 0,1,2 -t 300 "$N" -- env "${args[@]}" "$iq" --no-fallback --verify-sweep "${input[@]}"
