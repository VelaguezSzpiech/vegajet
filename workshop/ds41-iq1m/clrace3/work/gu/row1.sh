#!/bin/bash
# row1.sh: forecast of down_row1 and down_m6 at one row with the current simulator, layers 4 (IQ1_S), 11 (IQ1_M), 10 (IQ2_XS); probe of clmega/work/dr1
cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; D=$P/clmega/work/dr1; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
for x in "4 iq1s" "11 iq1m" "10 iq2xs"; do set -- $x
NEW=$P/clrace3/work/mod/m20dt/vj_ds41_iq1m_down_row1_f32_$2.hsaco BLK=1024 systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 SIM_MEM_GB=4 nice -n19 taskset -c 0-8,12-20 python3 /srv/dev/projects/irongate/sim/record.py --summary r1-$1.json --out r1-$1.jsonl -- $D/probe $M $P/clkern/work/pair/in.bin $P/iq1s/work/splitS/test-prose/trace $P/clrace3/work/mod/m20dt $1 100 > r1-$1.log 2>&1; echo rc=$? >> r1-$1.log; done
