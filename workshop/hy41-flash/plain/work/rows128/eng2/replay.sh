#!/bin/bash
# replay.sh   both text end runs on the CPU stand-in, then with planted errors, then a list that never has a full batch of 64 behind 128 (must fail)
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain/engine_rows2; rm -rf $O/replay-state; mkdir -p $O/dump-dry; . $W/ends.sh; . $W/engine_args.sh; cd $W
export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1 PAUSE=0
one() { local n=$1 k=$2; shift 2; engine_args 64 ends $O/dump-dry "$@"; SLIDE_K=$k $R/sim.sh timeout 1700 $O/replay "${A[@]}" > replay-$n.log 2>&1; echo "rc=$?" >> replay-$n.log; }
sha256sum $O/hy41_prefill_engine > replay.sha
ENDS=$ENDS_A one a 1; ENDS=$ENDS_B one b 43; ENDS=129,130,131,192,193 one plant 1 --plant-ends; ENDS=192,193 one cover0 1; ENDS=129,192 one cover1 1
for n in a b plant cover0 cover1; do echo "== $n $(grep '^rc=' replay-$n.log)"; grep -E "^(ENDS|FATAL)" replay-$n.log | cut -c1-240; grep -c "^END .*last logits equal, .* equal" replay-$n.log; grep "DIFFER" replay-$n.log | cut -c1-150; done
