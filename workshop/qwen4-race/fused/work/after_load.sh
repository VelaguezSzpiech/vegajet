#!/bin/sh
# CPU work for the gap after DeepSeek's load: continue the test paused by hand, full check of the current source, llama.cpp token by token on the odd prompt.
cd /srv/dev/projects/qwen4-race/fused/work
for p in $(cat paused_by_hand 2>/dev/null); do case "$(readlink /proc/$p/exe)" in */qwen4-race/*) kill -CONT $p;; esac; done; : > paused_by_hand
sh check.sh /srv/dev/projects/qwen4-race/fused/src /srv/dev/projects/qwen4-race/fused/build18 > check18.txt 2>&1 & c=$!
( cd ref; T=6 UB=1 timeout 400 ./run.sh p28.txt r28_1.log; cat r28_1.log )
wait $c; echo "check exit $?"; grep -E "FAIL|exit|mismatch|ar_hc_combine" check18.txt build18/build.log ../build18/build.log 2>/dev/null | cut -c1-170
