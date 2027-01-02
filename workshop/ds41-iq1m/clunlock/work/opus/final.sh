#!/bin/bash
# final.sh: the joint card probe card4 with the published simulator: each kernel pair on real layers (summary per layer for the proofs), then mixed routings and widths
cd "$(dirname "$0")"; IG=/srv/dev/projects/irongate/sim; export SIM_WORKERS=${W:-3} NOHOST=1 SIM_MEM_GB=5
B="vj_ds41_iq1m_down_m6_f32_iq1s:320:256 vj_ds41_iq1m_down_rows_f32_iq1s:60:1024 vj_ds41_iq1m_down_m6_f32_iq1m:320:256 vj_ds41_iq1m_down_rows_f32_iq1m:60:1024 vj_ds41_iq1m_down_m6_f32_iq2xs:320:256 vj_ds41_iq1m_down_rows_f32_iq2xs:60:1024"
R(){ s=$1; l=$2; nice -n17 python3 $IG/record.py --summary sim/$s.json --out sim/c5.jsonl -- $PWD/card4 $PWD/card4mod 1 $PWD/fix/L$l.bin -- $B 2>&1 | grep -E "MEASURED|FAIL|WARN|rror|shape|^mix|fit|PASS|rc=" | sed "s/^/$s real=1: /"; }
{ python3 -c "import sys; sys.path.insert(0,'$IG'); import card; print('simulator',card.version())"; (cd card4mod; sha256sum *.hsaco)
for l in 7 10 11 26 38 4 20; do NODOWN=1 R v_gu_$l $l; done
for l in 4 11 10 26 38; do NOGU=1 R v_dn_$l $l; done; echo REAL DONE
for g in 3 7 101 102 103 104 105 200; do GMIX=$g R v_mix_$g 7; done
for l in 4 11 10; do for n in 1 2 5; do NOGU=1 ADD0=1 MIX=$n R v_dnmix_$l-$n $l; done; for n in 3 7 9 12; do NOGU=1 ADD0=1 SPARSE=$n R v_dnsp_$l-$n $l; done; done; echo DONE; } > final.log 2>&1
