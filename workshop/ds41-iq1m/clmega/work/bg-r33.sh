#!/bin/bash
# bg-r33.sh: b/r33 + mod/m13 (m12 with down_row1 and dsmoe's dense_row1_pairs, without router_gu_row1)
set -e; cd "$(dirname "$0")"; run="taskset -c 0-8,12-20"
$run ./build.sh r33
rm -rf mod/m13; mkdir -p mod/m13; cp -p mod/m12/*.hsaco mod/m13/; rm -f mod/m13/*router_gu_row1*
export SRC=$PWD/../src GATEBIN=$(dirname $(find gbuild -name vj_hsaco_gate -type f | head -1))
for k in vj_ds41_iq1m_down_row1_f32_iq1s vj_ds41_iq1m_dense_row1_pairs; do $run python3 buildmod.py m13 $k | tail -2; done
(cd mod/m13; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done | sort -k3 > SHA256SUMS; wc -l SHA256SUMS)
sha256sum mod/m13/*row1_pairs*.hsaco ../../dsmoe/work/mod_row1pairs/*.hsaco | cut -c1-90
ln -sfn $PWD/mod/m13 b/r33/mod
