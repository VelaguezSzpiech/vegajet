#!/bin/bash
# replays behind the +q8 forecast (order of the coordinator)
cd /srv/dev/projects/hy41-flash/draft/work
while pgrep -f "work/simset.sh short best6" >/dev/null; do sleep 5; done
for k in 0 127; do Q8=1 GEN=8 SLIDE_K=$k ARMS=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two,ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two@draft,ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two@draft8 ../../sim.sh timeout 900 ./replay.sh > replay-q8-$k.log 2>&1; echo "rc=$?" >> replay-q8-$k.log; done
