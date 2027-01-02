#!/bin/bash
# densemodel.sh --cpu|NAME [FAR] [REPS] [ROWS]: whole model, one load, q_b / output_a / output_b of 40 layers from today's layout (arm 0) and from p8 (arm 1, switch densep8) in turn,
# one to six rows, real text at 1,200 words and then position FAR (KV and index filled with repeated real rows: speed and bits of the arms, nothing about the answers).
# Both arms in one load: today's kernels cannot read p8, so VJ_IQ_DENSE_P8=2 holds the three matrices a second time (about 1.2 GB on cards 0 and 2, less on card 1). The card limit is
# 31.5 instead of 30.2 GiB, the expert placement is the usual S302: both arms, and today's version, have the same experts in card memory. The final form (=1) stores them once.
# Arm 0 is the live path: one row with output_a and output_b joined (switch row1pairs). Both arms with the switches for long context.
# REPS 10: 24 hit the 300 s limit (dmodel1); from its times 10 end by about 240 s. ROWS (default 1,2,3,4,5,6): "1" with REPS 61 is the run for one row alone, read by densemodel_read.py one LOG...
# Reading rule, fixed before the run: python3 densemodel_read.py cards/NAME.log
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; D=/srv/dev-bulk/builds/ds41-iq1m-clprefill/${BUILD:-dm1}; N=${1:?NAME or --cpu}; FAR=${2:-1047920}; REPS=${3:-10}; ROWS=${4:-1,2,3,4,5,6}
[[ ! -s $D/diff ]] || { echo "build from committed source first"; exit 2; }
(cd $D/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
# module gate of the loader over every file of the build
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1) || { grep -E "FATAL|gate FAIL" <<<"$g" | head -5; echo "MODULE GATE: refused"; exit 1; }; echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") files pass, 0 fail"
A=$((1<<49|1<<45|7<<56)); X=$((1<<63)); a=$((0x2000df597ffa|A)); b=$((0x20005f5b5ffa|A)); M1=$(printf '0x%x,0x%x' $a $((a|X))); M6=$(printf '0x%x,0x%x' $b $((b|X)))
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf); mkdir -p traces
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$D/mod" "$P/main/work/t26/in26/fit-code.in" 1200)
cmd=(taskset -c 0-8,12-20 env VJ_IQ_DENSE_P8=2 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
  VJ_IQ_EXPERT_ORDER=1 VJ_IQ_SWEEP_OPTS="$M1" VJ_IQ_SWEEP_OPTS_M1="$M1" VJ_IQ_SWEEP_OPTS_M2="$M6" VJ_IQ_SWEEP_OPTS_M3="$M6" VJ_IQ_SWEEP_OPTS_M4="$M6" VJ_IQ_SWEEP_OPTS_M5="$M6" VJ_IQ_SWEEP_OPTS_M6="$M6"
  VJ_IQ_SWEEP_M=$ROWS VJ_IQ_SWEEP_WARM=1 VJ_IQ_SWEEP_REPS=$REPS VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_SWEEP_SINGLE=0 VJ_IQ_EXACT=0 VJ_IQ_WALK=0 VJ_IQ_PAUSE_SEC=45 VJ_IQ_FAR="$FAR" "$D/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}" > "traces/dry-$FAR.log" 2>&1 || { tail -5 "traces/dry-$FAR.log"; echo "DRY RUN: refused"; exit 1; }
grep -E "KERNEL FILES|dense p8 copy|DERIVED rank=" "traces/dry-$FAR.log" | cut -c1-260; tail -1 "traces/dry-$FAR.log" | cut -c1-260
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clprefill "${cmd[@]}"; [[ $N != --cpu ]] || exit 0
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=clprefill "$P/card.sh" -c 0,1,2 -t 300 -p dense-p8-whole-lines -d "Whole model: three attention matrices in a layout made for these cards, off and on in turn, one to six words at once, short and very long context, same bits demanded" "$N" -- "${cmd[@]}"
