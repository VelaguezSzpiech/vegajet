#!/bin/bash
# Private offline timing control. No changes to the installed simulator.
set -eu
cd "$(dirname "$0")"; export W=$PWD TMPDIR=$PWD/tmp SIM_WORKERS=3 SIM_MEM_GB=6 PYTHONDONTWRITEBYTECODE=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; sim=/srv/dev/projects/irongate/sim; d=$W/tmp/diag
mkdir -p "$d"; cp $sim/{record.py,isa.py,card.py,fakekfd.cpp,fakehip.inc,fakekfd.so} "$d/"
if [ ! -e "$d/emu.cpp" ]; then cp $sim/emu.cpp "$d/"; patch "$d/emu.cpp" <exit.patch; fi
for m in 30 16; do
 export SIM_TRACES=$W/tmp/ctrl$m
 echo "DIAGNOSTIC REPLAY M=$m"
 nice -n19 python3 -B "$d/record.py" -- "$O/forecast_hc" "$m"
 nice -n19 python3 -B replay.py "$SIM_TRACES"
done
