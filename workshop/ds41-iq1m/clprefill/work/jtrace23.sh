#!/bin/bash
# waits for clmega's mega12-p1200 (order of the coordinator), then submits the trace once; no speed claim
cd "$(dirname "$0")"; . ./env.sh
for i in $(seq 700); do awk -F'\t' '$2=="clmega" && $3=="mega12-p1200" && $5!="rc=queue"{f=1} END{exit !f}' ../../CARD-LOG.tsv && break; sleep 10; done
awk -F'\t' '$2=="clmega" && $3=="mega12-p1200" && $5!="rc=queue"{f=1} END{exit !f}' ../../CARD-LOG.tsv || { echo "mega12-p1200 not finished, nothing submitted"; exit 3; }
[ -e joint23.tsv ] && { echo "joint23.tsv exists"; exit 2; }
for i in $(seq 100); do VJ_LANE=clprefill ../../card.sh -m "trace: where the cards wait in the joint build, input for the simulator and the table per block" -c 0,1,2 -t 150 -d "Shows how long each card works and waits in every part of reading a 1200-token prompt, no speed claim" jtrace23 -- env VJ_CODE_VRAM=1 VJ_STEP_TIMELINE=1 VJ_IQ_TILE_PIPE=1 VJ_IQ_REPS=0 VJ_IQ_TILE_TIMELINE="$PWD/joint23.tsv" "$PWD/pre24/iq_tile_prefill" "$G" "$P" "$PWD/pre24/mod" "$PWD/in/fit-code.in" 1280 1200 > jtrace23.out 2>&1; rc=$?; grep -qE "goes first|try later" jtrace23.out || break; sleep 25; done
echo "card.sh rc=$rc"; tail -4 jtrace23.out | cut -c1-300; [ $rc = 0 ] && python3 phase_times.py joint23.tsv && python3 joint_times.py joint23.tsv
