#!/bin/bash
# final kernel file: six rows, one row, fewer rows; prompt modules with merged sources come later
cd "$(dirname "$0")"; SF=/srv/dev/projects/irongate/sim/forecast; while pgrep -f "work/p8/probet" >/dev/null; do sleep 5; done
R(){ o=$1; shift; ../lim.sh env SIM_WORKERS=3 SUMMARY=$PWD/f/$o.json "$@" > f/$o.txt 2>&1; }
for m in 0 1 2; do R six.$m KINDS=8 ROWS=6 $SF $PWD/f/probe $PWD/oldm6.hsaco $PWD/prod.hsaco $m; done
for m in 0 1 2; do R two.$m KINDS=8 ROWS=2 $SF $PWD/f/probe $PWD/oldm6.hsaco $PWD/prod.hsaco $m; done
for m in 0 1 2; do R one.$m $SF $PWD/f/probe1 $PWD/../r64/old.hsaco $PWD/prod.hsaco $m; done
for k in 3 4 5; do R r$k.2 KINDS=8 ROWS=$k $SF $PWD/f/probe $PWD/oldm6.hsaco $PWD/prod.hsaco 2; done
echo done > f/done
