#!/bin/bash
# mix.sh OBJ: random routings and expert widths, add 0 and 1, bit for bit against the current kernel
cd "$(dirname "$0")"; for m in 1 2 3 4 5 6; do MIX=$m SIM_WORKERS=6 nice -n15 python3 simtool/record.py --out sim/mix$m.jsonl -- $PWD/down_probe $PWD/sim/r_$1 1 $PWD/fix/L$([ $((m%2)) = 0 ] && echo 20 || echo 7).bin -- x0@vj_ds41_iq1m_down_m6_f32_iq1s:320:256 rows@vj_ds41_iq1m_down_rows_f32_iq1s:60:1024 2>&1 | grep -E "FAIL|bitEq|PASS|rror|Assert" | grep -v "x0@" | sed "s#/srv.*fix/##;s/^/mix $m /"; done
