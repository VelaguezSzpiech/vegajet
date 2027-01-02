#!/bin/bash
# trace2: one 1,200-token prompt with set fa, launches of BOTH queues (lines P and A), no speed claim. Needs the right to trace in card_gate.py
cd "$(dirname "$0")"; . ./env.sh; [ -e fa24.tsv ] && { echo "fa24.tsv exists"; exit 2; }
for i in $(seq 150); do VJ_LANE=clpipe ../../card.sh -m "trace: why the router phase grew 84 ms with the exchange in a second queue, and what still waits" -c 0,1,2 -t 200 -d "Shows how long each card works and waits in every part of reading a 1200-token prompt with both queues, no speed claim" trace2 -- env VJ_CODE_VRAM=1 VJ_STEP_TIMELINE=1 VJ_IQ_TILE_PIPE=1 VJ_IQ_TILE_SET=fa VJ_IQ_REPS=0 VJ_IQ_TILE_TIMELINE="$PWD/fa24.tsv" "$PWD/b05/iq_tile_prefill" "$G" "$P" "$PWD/b05/mod" "$PWD/in/fit-code.in" 1280 1200 > trace2.out 2>&1; rc=$?; grep -qE "goes first|try later|already has" trace2.out || break; sleep 20; done
echo "rc=$rc"; tail -4 trace2.out | cut -c1-300
