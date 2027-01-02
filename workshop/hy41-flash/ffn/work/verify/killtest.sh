#!/bin/bash
# killtest.sh   18 given + 7 generated tokens: once without a stop, once killed (kill -9) after two generated positions and once more after the next, then finished. Same bytes?
cd "$(dirname "$(readlink -f "$0")")"; O=/srv/dev-bulk/builds/hy41/ffn/refres/t; mkdir -p $O/whole $O/cut; c=short:$O/ids18.i32:7:all
SAVE= ./refrun.sh $O/whole 8 $c > $O/whole.log 2>&1; echo "whole rc $?"
for n in 20 21; do ./refrun.sh $O/cut 8 $c > $O/cut$n.log 2>&1 & 
  for i in $(seq 600); do grep -q "position $n" $O/cut$n.log 2>/dev/null && break; sleep .3; done; sleep 2; pkill -9 -f "hy41_ref_resume .* $O/cut 512 8 4 $c"; wait; echo "killed behind position $n"; done
./refrun.sh $O/cut 8 $c > $O/cut-end.log 2>&1; echo "rest rc $?"; grep -h "goes on" $O/cut21.log $O/cut-end.log
cmp $O/whole/short.hyg $O/cut/short.hyg && cmp $O/whole/short.experts.tsv $O/cut/short.experts.tsv && echo "KILLTEST PASS: same bytes, $(stat -c %s $O/cut/short.hyg)"; ls -la $O/cut
