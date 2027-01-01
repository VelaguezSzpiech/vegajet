#!/bin/sh
# 3-card MI50 real-weight 40-layer SINGLE-LOAD benchmark & correctness check (packs 4 prompts into ONE 52 GB load!)
set -eu
W=/srv/dev-bulk/builds/m5n/neon220/work
BIN=$W/build_opt/vj_m5n_engine
G=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4
PROMPTS=$W/real_combo.jsonl

cat /srv/dev-bulk/builds/m5n/wins/work/short.jsonl /srv/dev-bulk/builds/m5n/wins/work/real.jsonl > "$PROMPTS"

EXTRA_ARGS="${1:-}"
OUT_LOG="${2:-$W/gpu_real40.log}"

echo "=== Real weights 40L SINGLE LOAD (args: $EXTRA_ARGS) ==="
timeout 225 "$BIN" --gguf "$G" --devices 0,1,2 $EXTRA_ARGS --prompts "$PROMPTS" > "$OUT_LOG" 2>&1
grep -E "VJ_M5N_RESULT|pre-baked|router packing|rank .* on|^path rank 0|^=== rank 0" "$OUT_LOG" | head -n 60
