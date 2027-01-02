#!/bin/bash
# all.sh: control first, then every shape with the row counts of a 1,200 token prompt (heavy columns), then two other input kinds with few rows
cd "$(dirname "$0")"; M=/srv/dev-bulk/builds/ds41-iq1m-clprefill/p2/mod
./sim.sh c.$1 $M ONLY=o_b2048 TOK=16 CONTROL=1
for s in q_b o_a o_b3072_cut o_b2048_cut o_b3072 o_b2048; do ./sim.sh f.$s $M ONLY=$s; done
for s in o_b2048 o_b2048_cut o_b3072 o_b3072_cut o_a q_b; do ./sim.sh k0.$s $M ONLY=$s TOK=48 KIND=0; ./sim.sh k2.$s $M ONLY=$s TOK=48 KIND=2; done; echo ALLDONE
