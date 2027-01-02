#!/bin/bash
# typed_full.sh: IQ1_M (layers 11, 26) and IQ2_XS (10, 38): new kernel against the current one, add 0 and 1; mixed and sparse shapes. One process each.
cd "$(dirname "$0")"; mkdir -p tparts; rm -f tparts/*; export SIM_WORKERS=3 PWD0=$PWD
one(){ l=$1; f=$2; v=$3; n=$4; [ $v = REAL ] || export $v=$n; [ $n = 0 ] && s="--summary sim/ty$l.json"; nice -n17 python3 simtool/record.py $s --out sim/tf$l$v$n.jsonl -- $PWD0/down_probe $PWD0/sim/typed 1 $PWD0/fix/L$l.bin -- vj_ds41_iq1m_down_m6_f32_$f:320:256 vj_ds41_iq1m_down_rows_f32_$f:60:1024 2>&1 | grep -E "FAIL|bitEq|PASS|rror|shape" | sed "s#/srv.*fix/##;s/^/$f L$l $v $n: /" > tparts/$l.$v.$n; }
export -f one; { for a in "11 iq1m" "10 iq2xs" "26 iq1m" "38 iq2xs"; do echo "$a REAL 0"; done; for a in "11 iq1m" "10 iq2xs"; do for n in 1 2 5 8; do echo "$a MIX $n"; done; for n in 1 3 4 7 9 12; do echo "$a SPARSE $n"; done; done; } | xargs -P 1 -L 1 bash -c 'one "$@"' _
{ cat simtool/VERSION; sha256sum sim/typed/*.hsaco; cat tparts/*; echo DONE; } > typed.log
