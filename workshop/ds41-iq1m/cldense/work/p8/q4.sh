#!/bin/bash
cd "$(dirname "$0")"; SF=/srv/dev/projects/irongate/sim/forecast; until [ -e f/done ]; do sleep 5; done
R(){ o=$1; shift; ../lim.sh env SIM_WORKERS=3 SUMMARY=$PWD/f/$o.json "$@" > f/$o.txt 2>&1; }
R dn6 KINDS=8 ROWS=6 $SF $PWD/f/probe $PWD/oldm6.hsaco $PWD/prod.hsaco 3
R dn1 $SF $PWD/f/probe1 $PWD/../r64/old.hsaco $PWD/prod.hsaco 3 4 5 6
echo done > f/done4
