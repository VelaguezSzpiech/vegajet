#!/bin/bash
# The cold precheck precedes 20 timed rounds; the timing sweep also checks its own windows.
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m
B=$PWD/b/r21
N=${1:?run name or --cpu}
pos=${2:-1200}
[[ $pos == 16 || $pos == 1200 ]]
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} && ! -s $B/diff ]]
orig=$(python3 pair.py); orig=${orig%,none}; orig=${orig/+idxfast/}
clean=${orig/+posty/}; clean=${clean/+routerx/}; clean=${clean/+nofence/}; clean=${clean/+idxpar/}; clean=${clean/+parcopy/}
clean=${clean#nofence+}; clean=${clean/+taskdirect/}
common=$clean+beginfast+router1
m1=$orig,none,${common/+mix/}+routerrow+mixpair
m6=$orig,none,$common
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=3 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_SWEEP_OPTS="$m6" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REPS=21 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "$B/iq" --no-fallback)
printf 'm1=%s\nm6=%s\n' "$m1" "$m6"
"${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clmega "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "$N" -- "${cmd[@]}"
