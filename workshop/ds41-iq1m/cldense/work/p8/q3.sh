#!/bin/bash
# final kernel file. One forecast per row count with all three shapes, so that it waits for a slot only once
cd "$(dirname "$0")"; SF=/srv/dev/projects/irongate/sim/forecast
R(){ o=$1; shift; ../lim.sh env SIM_WORKERS=3 SUMMARY=$PWD/f/$o.json "$@" > f/$o.txt 2>&1; }
R six KINDS=8 ROWS=6 $SF $PWD/f/probe $PWD/oldm6.hsaco $PWD/prod.hsaco 0 1 2
R one $SF $PWD/f/probe1 $PWD/../r64/old.hsaco $PWD/prod.hsaco 0 1 2
R t2 $SF $PWD/f/probet $PWD/t3072_1005.hsaco $PWD/t3072_1008.hsaco 2 32
R two KINDS=8 ROWS=2 $SF $PWD/f/probe $PWD/oldm6.hsaco $PWD/prod.hsaco 0 1 2
for k in 3 4 5; do R r$k KINDS=8 ROWS=$k $SF $PWD/f/probe $PWD/oldm6.hsaco $PWD/prod.hsaco 2; done
echo done > f/done
