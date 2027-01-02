#!/bin/bash
# replay.sh   the whole program on the CPU stand-in: 1. the arms of the card run (384 positions), 2. every text end 1 to 127 and the whole text, exact64 against rows128, two decoded tokens
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain/engine_rows1; rm -rf $O/replay-state; STATE=$O/replay-state DEC=$O/replay-state/dec BUDGET=100000; . $W/engine_args.sh; cd $W
export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1 PAUSE=0 ARMTOK=384
{ date; sha256sum $O/hy41_prefill_engine; echo "== replay arms"; engine_args 64 arms $O/dump-dry --arm-list same8,rows128; SLIDE_K=1 VJ_REPLAY_KERNELS=1 $R/sim.sh timeout 1500 $O/replay "${A[@]}"; echo "rc=$?"
engine_args 64 arms $O/dump-dry; Z=(); for ((i=0;i<${#A[@]};i++)); do case ${A[i]} in --repeat|--pause) i=$((i+1));; *) Z+=("${A[i]}");; esac; done
echo "== replay ends"; SLIDE_K=43 $R/sim.sh timeout 2400 $O/replay "${Z[@]}" --rows128 --pause 0 --decode-after 2 --ends 0:127; echo "rc=$?"; date; } > replay.log 2>&1; rm -rf $O/replay-state
