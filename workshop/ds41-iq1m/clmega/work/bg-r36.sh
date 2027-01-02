#!/bin/bash
# engine r36 (r64 without head) and kernel folder m15 (m14 + the 64-row copy kernel)
set -e; cd "$(dirname "$0")"; run="taskset -c 0-8,12-20"
rm -rf mod/m15; mkdir -p mod/m15; cp -p mod/m14/*.hsaco mod/m15/
$run ./build.sh r36 $PWD/mod/m15
export SRC=$PWD/../src GATEBIN=$(dirname $(find gbuild -name vj_hsaco_gate -type f | head -1))
$run python3 buildmod.py m15 vj_ds41_iq1m_dense_r64 | tail -3
(cd mod/m15; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done | sort -k3 > SHA256SUMS; wc -l SHA256SUMS)
