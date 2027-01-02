#!/bin/bash
# one read per group and block: bit check on four layers, then the same code with 40 registers declared (simulator only)
cd "$(dirname "$0")"; K=vj_ds41_iq1m_down_m6_f32_iq1s; export SIM_WORKERS=4; R="nice -n19 python3 $PWD/simtool/record.py"
while pgrep -f "^/bin/bash ./ablate.sh" >/dev/null; do sleep 3; done
$R --out sim/one.jsonl -- $PWD/down_probe $PWD/sim/one 1 $PWD/fix/L4.bin $PWD/fix/L7.bin $PWD/fix/L20.bin $PWD/fix/L30.bin -- x0@$K:320:256 x2@down_x2:320:256
ADD0=1 $R --out sim/onefit.jsonl -- $PWD/down_probe $PWD/sim/onefit 1 $PWD/fix/L4.bin $PWD/fix/L7.bin -- x0@$K:320:256 x2@down_x2:320:256
for f in one onefit; do echo "== $f"; python3 show.py sim/$f.jsonl; done
