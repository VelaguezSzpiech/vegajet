#!/usr/bin/env bash
# w30 end-to-end offline build + audit. Compile-only: TheRock 7.12, gfx906, no device is ever opened.
#   ./scripts/run_all.sh          build the 4 objects, gate them, run the CPU parity harness, print the accounting
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p hsaco logs test

echo "=== toolchain ==="
/srv/dev/opt/therock-7.12/bin/hipcc --version | head -2

echo
echo "=== build (hipcc --genco --offload-arch=gfx906 -O3) ==="
for k in vj_ds41_hc_pre_fused vj_ds41_hc_post_ar_fused vj_mla_olora_fused_wob vj_mla_kv_ring_f32in; do
  ./scripts/build_one.sh "src/$k.hip" hsaco "$k"
done

echo
echo "=== hard HSACO gates (VGPR<=64, 0 spills, 0 B scratch, lds_dword=0, s_bfe_i64=0, .text<=24576) ==="
python3 scripts/gate_audit.py hsaco/vj_ds41_hc_pre_fused.hsaco hsaco/vj_ds41_hc_post_ar_fused.hsaco \
  hsaco/vj_mla_olora_fused_wob.hsaco hsaco/vj_mla_kv_ring_f32in.hsaco --json logs/gates.json --md logs/gates.md

echo
echo "=== ledger-rule audit (static) ==="
python3 scripts/ledger_audit.py

echo
echo "=== CPU parity harness (float32 kernel arithmetic vs float64 model.py) ==="
g++ -O2 -std=c++17 -I src -o test/test_fused_parity test/test_fused_parity.cpp -lm
./test/test_fused_parity --json logs/parity.json

echo
echo "=== launch accounting ==="
python3 scripts/launch_accounting.py
