#!/bin/bash
# list.sh   bytes over the cards' links per launch: one-row step (list1.log), passes over 1 to 4 rows (listk.log)
E=/srv/dev-bulk/builds/hy41/decode3/early; W=/srv/dev/projects/hy41-flash/decode3/work/early; H=/srv/dev/projects/hy41-flash/heavy.sh; cd /srv/dev-bulk/builds/hy41/decode3/w-early; export TMPDIR=$E
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
for t in list1 listk; do $H timeout 600 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. $E/$t.cpp -o $E/$t || exit 1; done
$E/list1 $A+downsl+engram3 > $W/list1.log; echo rc $?
$E/listk $A < /srv/dev-bulk/builds/hy41/decode3/en3k/limits > $W/listk.log; echo rc $?
