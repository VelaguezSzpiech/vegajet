#!/bin/bash
cd /srv/dev/projects/hy41-flash/draft/work
for k in 0 127; do AT=221 Q8=1 GEN=8 SLIDE_K=$k ARMS=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two,ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two@draft,ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two@draft8h ../../sim.sh timeout 900 ./replay.sh > replay-8h-$k.log 2>&1; echo "rc=$?" >> replay-8h-$k.log; done
