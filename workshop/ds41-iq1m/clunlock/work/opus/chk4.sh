#!/bin/bash
# chk4.sh: the joint card probe (card4) on the simulator that stops at bad addresses: Down of three formats on the layers of the card run first, then mixed routings
cd "$(dirname "$0")"; export SIM_WORKERS=${W:-3} NOHOST=1 SIM_MEM_GB=5; R(){ nice -n17 python3 simb75/record.py --summary sim/$1.json --out sim/c4.jsonl -- $PWD/card4 $PWD/card4mod 1 "${@:2}" -- $(cat arms2.txt) 2>&1 | grep -E "MEASURED|FAIL|rror|shape|mix|fit|PASS|outside|rc=" | sed "s/^/$1: /"; }
{ python3 -c "import sys; sys.path.insert(0,'simb75'); import card; print('simulator',card.version())"; cat card4mod/SHA256SUMS
for l in 4 11 10 26 38; do NOGU=1 R dn$l $PWD/fix/L$l.bin; done; NODOWN=1 R q14 $PWD/fix/L4.bin; echo REAL DONE
for g in 7 100 101 102 103 104 105 106 107 200 201; do GMIX=$g R mix$g $PWD/fix/L7.bin; done
for l in 4 11 10; do for n in 1 2 5; do NOGU=1 ADD0=1 MIX=$n R dnmix$l-$n $PWD/fix/L$l.bin; done; for n in 3 7 9 12; do NOGU=1 ADD0=1 SPARSE=$n R dnsp$l-$n $PWD/fix/L$l.bin; done; done; echo DONE; } > chk4.log 2>&1
