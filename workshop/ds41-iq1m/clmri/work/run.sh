#!/bin/bash
# Trace a CPU-qualified combined build only when the integration run cannot supply the trace.
# VJ_DESC='...' bash run.sh BUILD_DIR NAME 16,1200 [VJ_FLOW_OPT=... ...] (r10+)
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
W=$R/clmri/work
B=$(realpath "$1"); N=$2; POS=$3; shift 3
: "${VJ_DESC:?describe the trace for the queue}"
[[ $POS == 16 || $POS == 1200 || $POS == 16,1200 ]] && [[ $N =~ ^[A-Za-z0-9_.-]+$ ]] || exit 2
if [[ $POS == 16,1200 ]]; then
  git -C "$W/../src" merge-base --is-ancestor aa2d723d "$(<"$B/commit")" || { echo 'Missing distinct arm and position trace paths'; exit 2; }
  [[ ! -e $W/traces/$N.tsv.p16.tsv && ! -e $W/traces/$N.tsv.p1200.tsv ]] || exit 2
fi
[[ -x $B/iq && -s $B/commit && -s $B/mod/SHA256SUMS && ! -e $W/traces/$N.tsv ]] || exit 2
grep -aq VJ_STEP_TIMELINE_FILE "$B/iq" || { echo 'No timeline instrumentation in this binary'; exit 2; }
for arg; do [[ $arg == VJ_*=* ]] || exit 2; done
pause=0; if [[ $POS != 16 ]]; then pause=45; fi
printf 'Trace build %s, position %s, %s\n' "$(<"$B/commit")" "$POS" "$*"
if git -C "$W/../src" grep -q 'hp + 573440u' "$(<"$B/commit")" -- core/ds41_iq1m_prefill_flow_m6.hpp; then
  echo 'Refused hardcoded window read offset; require clmega 50b67416 or equivalent'; exit 2
fi
[[ -s $B/mod/vj_kfd_base.hsaco ]] || { echo 'Missing vj_kfd_base.hsaco'; exit 2; }
args=("$@" VJ_IQ_VERIFY_FLOW=1 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_IQ_PAUSE_SEC=$pause VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=41 VJ_IQ_EXACT=1 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$W/traces/$N.tsv")
input=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf "$R/iq1s/work/place/S302.place" "$B/mod" "$R/main/work/t26/in26/fit-code.in" "$POS")
# The sweep accepts a position list; --dry accepts only one at a time.
for pos in ${POS//,/ }; do
  env "${args[@]}" "$B/iq" --no-fallback --dry "${input[@]:0:4}" "$pos"
done
if [[ ${DRY_ONLY:-0} == 1 ]]; then
  exec python3 -I "$R/preflight.py" env "${args[@]}" "$B/iq" --no-fallback --verify-sweep "${input[@]}"
fi
VJ_LANE=clmri "$R/card.sh" -m 'trace: attribute the merged step to critical path packets, no speed claim' -c 0,1,2 -t 300 "$N" -- env "${args[@]}" "$B/iq" --no-fallback --verify-sweep "${input[@]}"
