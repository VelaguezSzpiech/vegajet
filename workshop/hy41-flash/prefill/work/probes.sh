#!/bin/bash
# probes.sh OUT: builds the three card probes into OUT
cd ${S:-/srv/dev/projects/hy41-flash/prefill/src}; for p in gemm expert ffn; do /srv/dev/projects/hy41-flash/heavy.sh /opt/rocm-6.4.1/bin/hipcc -std=c++20 -O2 -mf16c -mavx2 -w -x c++ -D__HIP_PLATFORM_AMD__ -I. -I/opt/rocm-6.4.1/include tools/hy41_prefill_${p}_probe.cpp -o $1/${p}_probe -L/opt/rocm-6.4.1/lib -lamdhip64 2>&1 | grep -E 'error|undefined|Killed' | head; ls -la $1/${p}_probe | cut -c20-; done; echo "probes built"
