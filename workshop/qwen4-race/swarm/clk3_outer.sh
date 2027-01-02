#!/bin/bash
D=/srv/dev/projects/qwen4-race/swarm
rm -f $D/clk/stop
bash $D/clockstep.sh $D/clk qwen4-clk3 > $D/log/clk3.step 2>&1 & H=$!
trap 'touch $D/clk/stop; wait $H' EXIT
$D/../lanes/bin/gpuq run --exclusive --wait 7200 --max-sec 1100 --stop-on-disconnect --purpose qwen4-clk3 --desc "How fast are 8, 16 and 30 Qwen4 chats at 118,000 tokens on the wall clock at 1282 and 1386 MHz, compared with 1725 MHz, over 60 seconds each?" -- bash $D/clk3_run.sh > $D/log/clk3.log 2>&1
echo "rc $?"
