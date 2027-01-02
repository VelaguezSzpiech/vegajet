#!/bin/bash
set -e; cd "$(dirname "$0")"; run="taskset -c 0-8,12-20"
$run ./build.sh r34
rm -rf mod/m14; mkdir -p mod/m14; cp -p mod/m13/*.hsaco mod/m14/; rm -f mod/m14/*router_gu_row1*
export SRC=$PWD/../src GATEBIN=$(dirname $(find gbuild -name vj_hsaco_gate -type f | head -1))
for k in vj_ds41_iq1m_down_row1_f32; do $run python3 buildmod.py m14 $k | tail -4; done
(cd mod/m14; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done | sort -k3 > SHA256SUMS; wc -l SHA256SUMS)
ln -sfn $PWD/mod/m14 b/r34/mod
