#!/bin/bash
# address cycles per vector load (ta): does one value explain every kernel with a card time?
cd "$(dirname "$0")"; K=vj_ds41_iq1m_down_m6_f32_iq1s; export SIM_WORKERS=6 ADD0=1; cp sy2w4.hsaco sim/hist/shared.hsaco; cp d6_even.hsaco sim/hist/even.hsaco; cp sx1.hsaco sim/hist/nox.hsaco
for ta in 8 12; do for x in v11:$K:320 offs:vj_ds41_iq1m_down_offsets_iq1s:320 noact_v9:$K:320 v9:$K:320 v12:$K:240 v13:$K:360 even:vj_ds41_iq1m_down_even_f32_iq1s:360 nox:down_x1:320 shared:down_x2:320; do IFS=: read f k g <<<"$x"
SIM_PAR="{\"ta\":$ta}" nice -n19 python3 simtool/record.py --out sim/sw.jsonl -- $PWD/down_probe $PWD/sim/hist 1 $PWD/fix/L7.bin -- $f@$k:$g:256 >/dev/null 2>sim/sw.err; echo "ta=$ta $f $(python3 -c "import json;print('%.1f'%json.loads(open('sim/sw.jsonl').readline())['us'])")"; done; done
