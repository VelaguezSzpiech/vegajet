#!/bin/bash
# full.sh: bit checks of the registered object (cardmod) on four layers and nine random shapes, one process each, frozen simulator.
# neg.log: the same probe must reject a kernel with wrong values, placed first, between and last.
cd "$(dirname "$0")"; mkdir -p sim/r_fin parts; rm -f parts/*; cp cardmod/vj_ds41_iq1m_down_rows_f32_iq1s.hsaco sim/r_fin/rows.hsaco; cp cardmod/vj_ds41_iq1m_down_m6_f32_iq1s.hsaco sim/r_fin/x0.hsaco; cp cardmod/{vj_kfd_base,vj_ds41_iq1m_down_even_f32_iq1s}.hsaco sx1.hsaco sim/r_fin/
export SIM_WORKERS=4 PWD0=$PWD
X=x0@vj_ds41_iq1m_down_m6_f32_iq1s:320:256; W=rows@vj_ds41_iq1m_down_rows_f32_iq1s:60:1024; E=vj_ds41_iq1m_down_even_f32_iq1s:360:256; N=sx1@down_x1:320:256
one(){ o=$1; m=$2; l=$3; shift 3; [ $m = 0 ] || export MIX=$m; nice -n17 python3 simtool/record.py --out sim/$o.jsonl -- $PWD0/down_probe $PWD0/sim/r_fin 1 $PWD0/fix/L$l.bin -- "$@" 2>&1 | grep -E "FAIL|bitEq|PASS|rror" | sed "s#/srv.*fix/##;s/^/$([ $m = 0 ] || echo "mix $m ")/" > parts/$o; }
export -f one
{ for l in 4 7 20 30; do echo "a$l 0 $l $X $W $E"; done; for m in 1 2 3 4 5 6 7 8 9; do echo "m$m $m $([ $((m%2)) = 0 ] && echo 20 || echo 7) $X $W"; done; echo "neg1 0 7 $X $N $W"; echo "neg2 0 7 $X $W $N"; } | xargs -P 2 -L 1 bash -c 'one "$@"' _
{ sha256sum sim/r_fin/*.hsaco; cat simtool/VERSION; cat parts/a4 parts/a7 parts/a20 parts/a30 parts/m?; echo DONE; } > full.log; cat parts/neg1 parts/neg2 > neg.log
