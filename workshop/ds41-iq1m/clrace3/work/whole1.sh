#!/bin/bash
# whole1.sh --cpu | NAME [REPS]: whole step on three cards, 1,200 words of real text (fit-code), one to six rows, build c19, modules m21.
# Both arms: today's draft switches + csarows, dense p8 stored once, VJ_IQ_M25_FAST=1, one expert order. Arm 1 adds gudeal, downtyped, gurowsq1, downtoks (0x4000081200000000).
# One load, order A B B A ..., every timed step after an untimed one of the same arm. One row is the control: both arms launch the same kernels there (lists20-1200.log).
# Reading rule, fixed before the run: python3 whole1_read.py cards/NAME.log
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$PWD; D=$W/b/c19; N=${1:?NAME or --cpu}; REPS=${2:-25}
[[ ! -s $D/diff && $(cat $D/commit) == c53db64a* ]] || { echo "build is not c53db64a"; exit 2; }
(cd mod/m21 && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
X=$((0x4000081200000000)); a=$((0x2000df597ffa|1<<53)); b=$((0x20005f5b5ffa|1<<53)); M1=$(printf '0x%x,0x%x' $a $((a|X))); M=$(printf '0x%x,0x%x' $b $((b|X)))
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$W/mod/m21" "$P/main/work/t26/in26/fit-code.in" 1200)
cmd=(taskset -c 0-8,12-20 env VJ_IQ_DENSE_P8=1 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
  VJ_IQ_SWEEP_OPTS="$M1" VJ_IQ_SWEEP_OPTS_M1="$M1" VJ_IQ_SWEEP_OPTS_M2="$M" VJ_IQ_SWEEP_OPTS_M3="$M" VJ_IQ_SWEEP_OPTS_M4="$M" VJ_IQ_SWEEP_OPTS_M5="$M" VJ_IQ_SWEEP_OPTS_M6="$M"
  VJ_IQ_SWEEP_M=1,2,3,4,5,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_SWEEP_REPS=$REPS VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_SWEEP_SINGLE=0 VJ_IQ_EXACT=0 VJ_IQ_WALK=0 VJ_IQ_PAUSE_SEC=45 "$D/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}" > tmp/whole1-dry.log 2>&1 || { tail -5 tmp/whole1-dry.log; echo "DRY RUN: refused"; exit 1; }
grep -E "KERNEL FILES|DERIVED rank=" tmp/whole1-dry.log | cut -c1-230 | tail -4
cmd+=(--verify-sweep "${args[@]}"); python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clrace3 "${cmd[@]}"; [[ $N != --cpu ]] || { echo "M1=$M1 M=$M"; exit 0; }
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_BATCH=0 VJ_LANE=clrace3 "$P/card.sh" -c 0,1,2 -t 300 -p iq1-experts-joint -d "Whole model, one to six words at once: new expert kernels off and on in turn on top of the version we keep, same results demanded, how much faster is a step" "$N" -- "${cmd[@]}"
