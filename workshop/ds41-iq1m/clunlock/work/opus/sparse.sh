#!/bin/bash
# sparse.sh [SEEDS]: shapes a RAM miss leaves (1 to 36 experts, 1 to 6 rows, tokens without experts), new kernel against the current one, add 0 and 1
cd "$(dirname "$0")"; mkdir -p sparse; [ -n "$KEEP" ] || rm -f sparse/*; export SIM_WORKERS=3 PWD0=$PWD
one(){ SPARSE=$1 nice -n17 python3 simtool/record.py --out sim/sp$1.jsonl -- $PWD0/down_probe $PWD0/sim/r_fin 1 $PWD0/fix/L7.bin -- x0@vj_ds41_iq1m_down_m6_f32_iq1s:320:256 rows@vj_ds41_iq1m_down_rows_f32_iq1s:60:1024 2>&1 | grep -E "FAIL|bitEq|PASS|rror|shape" | sed "s#/srv.*fix/##;s/^/seed $1 /" > sparse/$1; }
export -f one; printf '%s\n' ${@:-1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16} | xargs -P 1 -I{} bash -c 'one {}'
{ cat simtool/VERSION; sha256sum sim/r_fin/{rows,x0}.hsaco; for i in $(ls sparse | sort -n); do cat sparse/$i; done; echo DONE; } > sparse.log
