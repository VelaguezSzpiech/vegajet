#!/bin/bash
# gur.sh LAYER [flags]: build the gate/up row prototype, simulate it, compare the bits with sim/g0 of the same layer
cd "$(dirname "$0")"; L=$1; shift; ./hc.sh opus/gu_rows.hip opus/gur "$@" 2>&1 | grep -E "error|vgpr"; python3 ../../src/tools/vj_strict_gate.py gur.hsaco | tail -1; cp gur.hsaco sim/gr/; rm -f sim/gr.bin
systemd-run --user --scope -q -p MemoryMax=3G env OUT=$PWD/sim/gr.bin SIM_WORKERS=${W:-2} nice -n17 python3 simnew/record.py --summary sim/gr.json --out sim/gr.jsonl -- $PWD/gur_probe $PWD/sim/gr $PWD/fix/L$L.bin 2>&1 | grep -E "FAILED|rror"; python3 units.py sim/gr.jsonl | cut -c1-260
python3 -c "
import numpy as np
a=np.fromfile('sim/g0.bin','u4').reshape(36,1024)[:,:768]; b=np.fromfile('sim/gr.bin','u4').reshape(36,1024)[:,:768]
e=(a==b); print('equal',e.mean()); print(e.mean(1).round(2))"
