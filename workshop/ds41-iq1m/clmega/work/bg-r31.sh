#!/bin/bash
# builds b/r31 + mod/m11 (m10 + router_gu_row1) and runs the CPU tests
set -e; cd "$(dirname "$0")"
run="taskset -c 0-8,12-20"
$run ./build.sh r31
mkdir -p mod/m11; cp -p mod/m10/*.hsaco mod/m11/; cp mod/m10/SHA256SUMS mod/m11/SHA256SUMS.new
SRC=$PWD/../src GATEBIN=$(dirname $(find gbuild -name vj_hsaco_gate -type f | head -1)) $run python3 buildmod.py m11 vj_ds41_iq1m_router_gu_row1
f=mod/m11/vj_ds41_iq1m_router_gu_row1.hsaco
{ grep -v router_gu_row1 mod/m11/SHA256SUMS.new; echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $(basename $f)"; } | sort -k3 > mod/m11/SHA256SUMS; rm mod/m11/SHA256SUMS.new
ln -sfn $PWD/mod/m11 b/r31/mod
/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf --notes $f | grep -E "vgpr_count|spill|group_segment_f|private_segment_f"
$run ./cpu_tests.sh
echo DONE
