#!/bin/sh
B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6"
ids=$(cat $B/mtp-prefill/work/ids.txt)
$W/wins/vj_m5n_engine $E --ids $ids -n 1 --dump $W/got_wins > $W/dump.log 2>&1
for b in base wins; do $W/$b/vj_m5n_engine $E --prompts $B/mtp-prefill/work/p40.jsonl --profile > $W/prof_$b.log 2>&1; done
