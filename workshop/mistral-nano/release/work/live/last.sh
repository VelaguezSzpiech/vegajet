#!/bin/bash
# last.sh BUILD: the last card slot: small-model tests of the final build, the live speed run, the owner's commands
cd /srv/dev-bulk/builds/m5n/release/work/live; B=/srv/dev-bulk/builds/m5n; bash $B/promptcache/work/block3.sh $1 small | tee small.txt; grep -q 'SMALL DONE' small.txt || exit 1
bash $B/release/work/live/live.sh $1 | tee live.txt; grep -q 'LIVE DONE' live.txt || exit 1
python3 $B/release/work/live/nano_real.py | tee nano.txt; ! grep -qE 'FAIL|STOPPED' nano.txt && echo "ALL DONE"
