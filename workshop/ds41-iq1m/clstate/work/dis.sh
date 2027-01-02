#!/bin/bash
/opt/rocm-6.4.1/lib/llvm/bin/llvm-objdump -d --no-show-raw-insn --disassemble-symbols=$1 ${2:-/srv/dev/projects/ds41-iq1m/clstate/work/b/mod/vj_ds41_iq1m_state.hsaco} | sed 's/ *\/\/.*//'
