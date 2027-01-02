#!/bin/bash
# emu_bt.sh PROBE: where the emulator run crashes
timeout 100 gdb -q -batch -ex run -ex "bt 6" --args env SMALL=1 PART=0 /srv/dev-bulk/builds/hy41/attn/emu_$1 kernels 2>&1 </dev/null | grep -E '^#|SIG|PASS|FAIL' | cut -c1-260
