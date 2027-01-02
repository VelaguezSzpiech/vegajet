#!/bin/bash
# build.sh kernel | probe : code object with registers, or the probe, into /srv/dev-bulk/builds/hy41/pq. Memory locks of light.sh
S=/srv/dev/projects/hy41-flash/pq/src; export S O=${O:-/srv/dev-bulk/builds/hy41/pq}; cd $S || exit 1
case $1 in
 kernel) /srv/dev/projects/hy41-flash/prefill/work/build.sh ${2:-ops/kernels/vj_hy41_pq_gemm.hip} ${@:3};;
 probe) p=${2:-hy41_pq_gemm_probe}; /srv/dev/projects/hy41-flash/light.sh /opt/rocm-6.4.1/bin/hipcc -std=c++20 -O2 -mf16c -mavx2 -w -x c++ -D__HIP_PLATFORM_AMD__ -I. -I/opt/rocm-6.4.1/include tools/$p.cpp -o $O/$p -L/opt/rocm-6.4.1/lib -lamdhip64 && ls -la $O/$p;;
esac
