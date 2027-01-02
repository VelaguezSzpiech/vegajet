#!/bin/bash
# chain-one.sh   after build16: gates, replay on the CPU, proof, loop steps, single-change run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-one-127.log; E=/srv/dev-bulk/builds/hy41/draft2/eng16
until ! pgrep -u "$USER" -f 'build16.sh' > /dev/null; do sleep 3; done
strings $E/hy41_engine | grep -q '@t2last' && [ $E/hy41_engine -nt $E/one-base.txt -o -n "$SKIPNT" ] || { ls -la --time-style=+%T $E/hy41_engine; tail -4 build16.log; echo "engine not fresh"; exit 2; }
: > gate16.log; for f in $E/mod/*.hsaco; do $E/hsaco_gate $f >> gate16.log 2>&1 || { echo "GATE REFUSES $f"; tail -2 gate16.log; exit 9; }; done; echo "gates ok"
./check/replay32.sh 127 > check/replay32.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -ac '^EXACT' $L)" -ge 11 ] || { echo "REPLAY NOT CLEAN"; tail -n 8 check/replay32.out | cut -c1-300; exit 9; }
{ echo "replay of the thirteen arms of one-run.sh, $(date): flow, launches, addresses; no kernel is computed"; grep -a 'address check\|refused calls' $L | sort | uniq -c; echo PASS; } > check/one-check.log; cat check/one-check.log
cd ../src; git add proofs/draft2-pick; git commit -qm "hy41/draft2: proof of the single-change run

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: <session-link> cd ../work
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 2 | cut -c1-250; }
l MEASURE draft2/work/cards/trace6.log "new arm against trace7 (base): ffn_in -107, ffn_out +51, out +50, q_a+kv_a +36, site_attn +71 with engram2"
l RANK "whole plain step, choice of changes" 7235 7025 "five changes brought 48 of 218 us: leave out what slows, add @soon and @in16, find the slow neighbours"
l LOOKUP "RAW-RACE.md, LEARNED.tsv, raw8, trace6, trace7: ffn_out_t slower on the cards, engram2 nothing on top; code list with extra kernels cost 170 us earlier"
l PROVE draft2-pick; l CPU draft2-pick
exec ./one-run.sh one1
