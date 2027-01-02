#!/bin/bash
# raw1.sh --cpu|NAME 16|1200: one load, base and rawpost (bit 47) alternating, one row. Proof slug: rawpost
set -euo pipefail; cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/raw1; N=${1:?--cpu or run name}; pos=${2:?16 or 1200}; [[ $pos == 16 || $pos == 1200 ]]
[[ $(<"$B/commit") == $(git -C ../src log -1 --format=%H -- core ops tools cmake) && ! -s $B/diff && $(realpath "$B/mod") == "$(realpath mod/f1)" ]] || { echo "binary is not the committed engine source"; exit 1; }
(cd "$B/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf); [[ ${#G[@]} == 1 && -s ${G[0]} ]]
b=0x5f597ffe; r=0x80005f597ffe; m1=$b,$r,$b,$r
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
reps=35; gate=(-p rawpost); [[ $pos == 16 ]] && { reps=6; gate=(-m 'exact: raw row front at 16 tokens, bit check before the speed test; no speed claim'); }
cmd=(taskset -c 9-11,21-23 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=4 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SWEEP_REPS=$reps "$B/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}"); python3 -I "$P/preflight.py" "${cmd[@]}"
[[ $N == --cpu ]] && exit 0
VJ_LANE=clrace6 "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "${gate[@]}" "$N" -- "${cmd[@]}"
