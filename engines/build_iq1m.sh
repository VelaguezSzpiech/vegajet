#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# build_iq1m.sh OUT: decode and probe programs of the RAM-offload DeepSeek engine into OUT/iq1m. OUT is a configured GPU build. CPU only.
set -euo pipefail
S=$(cd "$(dirname "$0")/.." && pwd); G=$(cd "$1" && pwd); D=$G/iq1m; mkdir -p "$D/o"; export S G D
CORE="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime quant_repacker tokenizer vram_planner"
T="ram_t1_decode iq_planes_probe iq_index_probe iq_prefill_decode iq_prefill_index_probe ds41_iq1m_card_verify"
{ for f in $CORE; do echo core/$f; done; for f in $T; do echo tools/$f; done; } | xargs -P "${JOBS:-4}" -I{} sh -c \
  'g++ -O2 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -I"$S" -I"$S/include" -I/usr/include/libdrm -I"$G/generated" -c "$S/{}.cpp" -o "$D/o/$(basename {}).o"'
rm -f "$D/core.a"; ar rcs "$D/core.a" $(for f in $CORE; do echo "$D/o/$f.o"; done)
for t in $T; do g++ -pthread -Wl,--gc-sections "$D/o/$t.o" "$D/core.a" -o "$D/$t"; done
echo "BUILT: $D"
