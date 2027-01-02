#!/bin/bash
# run2.sh --cpu|NAME 16|1200|16,1200 base|p8 [trace]   the whole step with packed matrices (base) or stored once as p8 (VJ_IQ_DENSE_P8=1), one AND six rows.
# No second copy (user, 2026-12-25), so base and p8 are two loads: same experts, same limit. LOGITS lines of both must be equal.
# Conditions: whole program on CPUs 9-11,21-23. S302, the same experts in both arms.
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/p4
N=${1:?--cpu or run name}; pos=${2:?16 or 1200}; A=${3:?base or p8}; T=${4:-}
[[ $pos == 16 || $pos == 1200 || $pos == 16,1200 ]]
[[ $(<"$B/commit") == $(<run2.commit) && ! -s $B/diff && $(realpath "$B/mod") == "$(realpath mod/p2)" ]]
(cd "$B/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} ]]
[[ $A == base || $A == p8 ]]; D=0; [[ $A == base ]] || D=1
m1=0x5f597ffe,0x5f597ffe
m6=0x5f5b5ffe,0x5f5b5ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
extra=(VJ_IQ_SWEEP_REPS=41); gate=(-p dense-p8)
LIM=30.2
if [[ $T == trace ]]; then
  mkdir -p traces; [[ ! -e traces/$N.tsv ]]
  extra=(VJ_IQ_SWEEP_REPS=3 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N.tsv")
  gate=(-m 'trace: attribute the p8 kernels at one and six rows, no speed claim')
fi
cmd=(taskset -c 9-11,21-23 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_IQ_DENSE_P8=$D VJ_IQ_CARD_LIMIT_GIB=$LIM VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_OPTS_M6="$m6" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "${extra[@]}" "$B/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=cldense "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "${gate[@]}" "$N" -- "${cmd[@]}"
