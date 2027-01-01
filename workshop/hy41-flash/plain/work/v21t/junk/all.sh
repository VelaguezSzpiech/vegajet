#!/bin/bash
# junk/all.sh   the card list and the release in junk memory, then the planted controls. slide 600 (stand-in only): hc_site +56 is card, tag; with card 0 and a tag up to 65535 it reads like the address of the prefill box at every slide up to 127
cd "$(dirname "$0")/.."; export PROMPTDIR=$PWD/prompts PROMPTS="2040 1 1985 129 64 2 63 33 17 3"
{ junk/run.sh short replay_t 0 "64 ends"; junk/run.sh v21 replay_v21 0 "64 read"; junk/run.sh v21same8 replay_v21 0 "64 read --same8"; junk/run.sh v21exact replay_v21 0 "64 read --exact64"
export PROMPTS="129 3"; for p in 1 2 3 4; do junk/run.sh plant$p replay_v21 $p "64 read"; done; } > junk/all.log 2>&1; echo DONE >> junk/all.log
