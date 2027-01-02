#!/bin/bash
# allmodel.sh --cpu|NAME [FAR] [REPS]: the merged version iq1m/clctx-all, whole model, one load: everything off (arm 0) against csarows + dense p8 + idxscan/idxcut (arm 1) in turn, one to six rows,
# real text at 1,200 words, then 262,064 and 1,047,856 (KV and index filled with repeated real rows: speed and bits of the arms, nothing about the answers). The older long-context switches are on in both arms.
# gudeal (62) and downtoks (36) are off in both. VJ_IQ_DENSE_P8=2 holds three matrices a second time, only for this comparison (card limit 31.5 instead of 30.2 GiB, same experts in card memory: S302).
# Reading rules, fixed before the run: python3 read.py ../cards/NAME.log
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=$T/all2; N=${1:?NAME or --cpu}; FAR=${2:-262128,1047920}; REPS=${3:-6}
[[ ! -s $D/diff && -z $(git -C $T/all status --porcelain) ]] && git -C $T/all diff --quiet $(cat $D/commit) HEAD -- . ":!tests" || { echo "build from committed source first"; exit 2; }
(cd $D/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1) || { grep -E "FATAL|gate FAIL" <<<"$g" | head -5; echo "MODULE GATE: refused"; exit 1; }; echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") files pass, 0 fail"
python3 $T/all/tests/address_halves_check.py $D/mod/*.hsaco | tail -1
A=$((1<<49|1<<45|7<<56)); X=$((1<<53|1<<54|1<<63)); a=$((0x2000df597ffa|A)); b=$((0x20005f5b5ffa|A)); M1=$(printf '0x%x,0x%x' $a $((a|X))); M6=$(printf '0x%x,0x%x' $b $((b|X)))
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$D/mod" "$P/main/work/t26/in26/fit-code.in" 1200)
cmd=(taskset -c 0-8,12-20 env VJ_IQ_DENSE_P8=2 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
  VJ_IQ_EXPERT_ORDER=1 VJ_IQ_SWEEP_OPTS="$M1" VJ_IQ_SWEEP_OPTS_M1="$M1" VJ_IQ_SWEEP_OPTS_M2="$M6" VJ_IQ_SWEEP_OPTS_M3="$M6" VJ_IQ_SWEEP_OPTS_M4="$M6" VJ_IQ_SWEEP_OPTS_M5="$M6" VJ_IQ_SWEEP_OPTS_M6="$M6"
  VJ_IQ_SWEEP_M=1,2,3,4,5,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_SWEEP_REPS=$REPS VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_SWEEP_SINGLE=0 VJ_IQ_EXACT=0 VJ_IQ_WALK=0 VJ_IQ_PAUSE_SEC=45 VJ_IQ_FAR="$FAR" "$D/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}" > dry.log 2>&1 || { tail -5 dry.log; echo "DRY RUN: refused"; exit 1; }
grep -E "KERNEL FILES|dense p8 copy|index_split|DERIVED rank=" dry.log | cut -c1-260; tail -1 dry.log | cut -c1-260
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clctx "${cmd[@]}"; [[ $N != --cpu ]] || exit 0
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=clctx VJ_BATCH=0 "$P/card.sh" -c 0,1,2 -t 300 -p long-all -d "Whole model: all finished decode improvements together, off and on in turn, one to six words at once, at 1,200, 262,000 and 1,048,000 words, same bits demanded" "$N" -- "${cmd[@]}"
