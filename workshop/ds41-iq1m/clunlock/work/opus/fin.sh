#!/bin/bash
# fin.sh: final row kernels (sim/fin) against the current ones on the current simulator (simnew), one process each. REAL: add 0 and 1.
cd "$(dirname "$0")"; mkdir -p tparts; export SIM_WORKERS=3 PWD0=$PWD
one(){ l=$1; f=$2; v=$3; n=$4; s=; [ $v = REAL ] && s="--summary sim/fin_$l.json" || export $v=$n; [ $v = REAL ] || [ $v = HOSTT ] || export ADD0=1; nice -n17 python3 simnew/record.py $s --out sim/ff$l$v$n.jsonl -- $PWD0/down_probe $PWD0/sim/fin 1 $PWD0/fix/L$l.bin -- vj_ds41_iq1m_down_m6_f32_$f:320:256 vj_ds41_iq1m_down_rows_f32_$f:60:1024 2>&1 | grep -E "FAIL|bitEq|PASS|rror|shape" | sed "s#/srv.*fix/##;s/^/$f L$l $v $n: /" > tparts/$l.$v.$n; }
export -f one; { for a in "4 iq1s" "11 iq1m" "10 iq2xs" "7 iq1s" "26 iq1m" "38 iq2xs"; do echo "$a REAL 0"; done; for a in "4 iq1s" "11 iq1m" "10 iq2xs"; do for n in 1 2 5; do echo "$a MIX $n"; done; for n in 3 7 9 12; do echo "$a SPARSE $n"; done; done; echo "20 iq1s REAL 0"; echo "30 iq1s REAL 0"; } | xargs -P 1 -L 1 bash -c 'one "$@"' _
{ python3 -c "import sys; sys.path.insert(0,'simnew'); import card; print('simulator',card.version())"; sha256sum sim/fin/*rows*.hsaco; cat tparts/*; echo DONE; } > fin.log
