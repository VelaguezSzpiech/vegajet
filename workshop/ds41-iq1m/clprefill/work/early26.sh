#!/bin/bash
# early26: start of the experts, base against early, 4 alternating rounds; goes in after the two staging checks
cd "$(dirname "$0")"; . ./env.sh
done_() { awk -F'\t' -v n=$1 '$2=="clprefill" && $3==n && $5!="rc=queue"{f=1} END{exit !f}' ../../CARD-LOG.tsv; }
until done_ mstep25 && done_ mtile25; do sleep 10; done
for i in $(seq 120); do VJ_LANE=clprefill ../../card.sh -p iq-tile-early-experts -c 0,1,2 -t 290 -d "Compares reading a 1200-token prompt with the usual order and with the experts starting earlier, results must stay identical" early26 -- env VJ_CODE_VRAM=1 VJ_IQ_TILE_EARLY_AB=1 VJ_IQ_REPS=4 "$PWD/pre26/iq_tile_prefill" "$G" "$P" "$PWD/pre26/mod" "$PWD/in/fit-code.in" 1280 1200 > early26.out 2>&1; rc=$?; grep -qE "goes first|try later|already has" early26.out || break; sleep 20; done
echo "early26 rc=$rc"; grep -E "MEASURED PREFILL|identical" cards/early26.log | cut -c1-200; tail -2 early26.out | cut -c1-250
