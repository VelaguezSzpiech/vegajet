#!/bin/bash
# regs.sh FLAGS: registers and spills of the engine kernels
cd "$(dirname $0)"; export TMPDIR=$PWD/../tmp ROCM_PATH=/opt/rocm-6.4.1
nice hipcc -O3 --offload-arch=gfx906 -std=c++17 "$@" -I../../src --offload-device-only -S -o t_k.s ../../src/ops/kernels/vj_ds41_iq1m_lut_iq1s.hip 2>&1 | grep -E "error" ; grep -E "^ +\.(vgpr_count|sgpr_count|private_segment_fixed_size|vgpr_spill_count|sgpr_spill_count|name): +[^ ]*$" t_k.s | grep -vE "name: +(a|hidden.*)$" | sed 's/  *//;s/_count//' | paste - - - - - -
