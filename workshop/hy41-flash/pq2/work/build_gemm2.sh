#!/bin/bash
# probe and code objects of the two-row product; the hash list is written only when everything was built
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); O=/srv/dev-bulk/builds/hy41/pq2; cd $W/../src; rm -f $O/SHA256SUMS.gemm2 $O/gemm2_probe
$W/build.sh gemm gemm2
$W/../../light.sh g++ -std=c++20 -O2 -Wall -D__HIP_PLATFORM_AMD__ -I. -I/opt/rocm-6.4.1/include tools/hy41_prefill_gemm2_probe.cpp -o $O/gemm2_probe -L/opt/rocm-6.4.1/lib -lamdhip64 -Wl,-rpath,/opt/rocm-6.4.1/lib
(cd $O; sha256sum gemm2_probe mod/vj_hy41_prefill_gemm.hsaco mod/vj_hy41_prefill_gemm2.hsaco > SHA256SUMS.gemm2); echo "built"
