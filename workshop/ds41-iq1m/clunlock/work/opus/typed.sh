#!/bin/bash
# typed.sh L:FMT...  first look at one layer per format, add 0
cd "$(dirname "$0")"; for a in "$@"; do l=${a%%:*}; f=${a##*:}; ADD0=1 SIM_WORKERS=3 nice -n17 python3 ${SIMDIR:-simtool}/record.py --summary sim/ty$l.json --out sim/ty$l.jsonl -- $PWD/down_probe $PWD/sim/typed 1 $PWD/fix/L$l.bin -- vj_ds41_iq1m_down_m6_f32_$f:320:256 vj_ds41_iq1m_down_rows_f32_$f:60:1024 2>&1 | sed 's#/srv.*fix/##' | grep -E "us=|FAIL|PASS|rror|^vj"; python3 units.py sim/ty$l.jsonl | tail -2; done
