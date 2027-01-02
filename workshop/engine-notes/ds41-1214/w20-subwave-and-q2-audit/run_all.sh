#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Reproduce every number in REPORT.md.  Offline only: a host C++ build, NumPy, and read-only
# access to the w16 pack, w12's header and the real safetensors shard.  Nothing here opens
# /dev/kfd, gpuq, rocm-smi or any live tree, and nothing is written outside $WORK.
set -euo pipefail

WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/srv/dev/opt/venvs/ds41-ref/bin/python
W12="$WORK/../w12-subwave-k768"
PACK="$WORK/../w16-step0-p0-fixes/pack-shard5-full"
SHARD=$MNT/e/models-test/deepseek-v4.1-flash-1214/model-00005-of-00048.safetensors
cd "$WORK"
mkdir -p build logs

echo "== 1/5 rebuild the tensor map of the pack (there is no pack.idx)"
$PY scripts/dump_pack_index.py "$PACK" "$SHARD" pack_shard5_index.tsv

echo "== 2/5 build the repack parity test (w12's header is included, not copied)"
g++ -std=c++17 -O2 -Wall -Wextra -I"$W12" -o build/test_planar_repack \
    test_planar_repack.cpp -pthread

echo "== 3/5 repack + kernel parity on real shard-5 weights"
./build/test_planar_repack pack_shard5_index.tsv "$PACK/pack-0000.vjdata" | tee logs/parity_repack.txt

echo "== 4/5 FP4 decode cross-check against w16's independent NumPy decoder"
$PY scripts/check_fp4_decode.py layers.2.ffn.experts.0.w1.weight | tee logs/decode_crosscheck.txt

echo "== 5/5 real-weight expert quantization Pareto audit"
$PY audit_real_expert_quant.py | sed 's/\r/\n/g' | grep -v 'expert .* done' | tee logs/audit_run.txt

echo
grep -q '^PASS (0 failures)' logs/parity_repack.txt && echo "   repack parity: PASS" || { echo "   repack parity: FAIL"; exit 1; }
grep -q 'result      : IDENTICAL' logs/decode_crosscheck.txt && echo "   fp4 decode:    PASS" || { echo "   fp4 decode:    FAIL"; exit 1; }
grep -q 'byte-identical to the pack: YES' logs/audit_run.txt && echo "   quantiser:     PASS" || { echo "   quantiser:     FAIL"; exit 1; }
echo "   all gates green"
