#!/bin/bash
# Offline recheck from the staging directory. Never execute HIP programs here.
set -euo pipefail
source env.sh
sha256sum --quiet -c "$B/PROTECTED.sha256"
for f in captures sources modules probes; do sha256sum --quiet -c "$f.sha256"; done
for m in {4..12}; do
    python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 40 --no-atomics \
        --src ops/kernels/m5n/vj_m5n_roll_strip.hip --kernarg-map tools/m5n/compact_abi.txt \
        --gate-bin-dir obj/gate "obj/long20_roll$m.co"
done
obj/cpu "$B/../release/work"
obj/dispatch
python3 -B audit.py
sha256sum --quiet -c "$B/PROTECTED.sha256"
echo 'PASS offline verification'
