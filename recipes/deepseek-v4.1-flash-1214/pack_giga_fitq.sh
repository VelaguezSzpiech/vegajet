#!/usr/bin/env bash
# Portable GIGA 6,248E FITQ t3/32 packer for DeepSeek-V4.1-Flash-1214 on 3x MI50 (gfx906)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PACKER="${VJ_PACKER:-$REPO_ROOT/build-fitq-gpu/vj_fp8_pack}"
SOURCE_DIR="${VJ_SOURCE_DIR:?Set VJ_SOURCE_DIR to official 48-shard DeepSeek-V4.1-Flash-1214 directory}"
ENGRAM_DIR="${VJ_ENGRAM_DIR:?Set VJ_ENGRAM_DIR to verbatim FP8 Engram shards 47-48 directory}"
QRONOS_DIR="${VJ_QRONOS_DIR:-$SCRIPT_DIR/qronos}"
OUT_DIR="${VJ_OUT_DIR:?Set VJ_OUT_DIR to target NVMe output directory}"
THREADS="${VJ_THREADS:-12}"
MAX_SEC="${VJ_MAX_SECONDS:-1450}"
USE_GPUQ="${VJ_USE_GPUQ:-0}"

KEEP_LIST="${VJ_KEEP_LIST:-$SCRIPT_DIR/model.fitq_t3_6248_pinned.vjscore}"
MTP_LIST="${VJ_MTP_LIST:-$SCRIPT_DIR/mtp_keep44_optimal.vjscore}"
ENGRAM_HASH="${VJ_ENGRAM_HASH:-$REPO_ROOT/tests/data/engram_hash_tables.bin}"
SHORTLIST="${VJ_SHORTLIST:-$REPO_ROOT/tests/data/dspark_shortlist_32k.bin}"

[[ -x "$PACKER" && -s "$KEEP_LIST" && -s "$MTP_LIST" ]] || {
  echo "Missing packer or keep-lists (check VJ_PACKER=$PACKER)" >&2
  exit 1
}
mkdir -p "$OUT_DIR"

args=(
  "$SOURCE_DIR" --fmt fitq_t3 --fitq-gpu --group 64 --no-fwht
  --q3-refit hybrid --q3-qronos "$QRONOS_DIR"
  --trunk-w4 --head-w4 --q4-refit
  --expert-keep-list "$KEEP_LIST" --mtp-keep-list "$MTP_LIST"
  --external-min-bytes 2000000000 --external-mirror "$ENGRAM_DIR"
  --threads "$THREADS" --metrics none
)

lease=1
while :; do
  extra=(--max-seconds "$MAX_SEC")
  if [[ -f "$OUT_DIR/pack.resume" ]]; then
    extra=(--resume --max-seconds "$MAX_SEC")
  elif [[ -f "$OUT_DIR/pack.json" && -f "$OUT_DIR/pack.idx" ]]; then
    break
  fi
  echo "=== GIGA 6,248E FITQ --fitq-gpu pass #$lease (${extra[*]}) ==="
  if [[ "$USE_GPUQ" == "1" ]]; then
    gpuq run --cards 0,1,2 --wait 30 --max-sec 1800 --purpose "giga_6248_fitq_gpu_p$lease" -- \
      env VJ_ALLOW_GPU=1 "$PACKER" "${args[@]}" "${extra[@]}" --out "$OUT_DIR" 2>&1 | tee "$OUT_DIR/convert_p${lease}.log"
  else
    "$PACKER" "${args[@]}" "${extra[@]}" --out "$OUT_DIR" 2>&1 | tee "$OUT_DIR/convert_p${lease}.log"
  fi
  [[ -f "$OUT_DIR/pack.resume" ]] || break
  lease=$((lease + 1))
  sleep 5
done

args_cpu=(
  "$SOURCE_DIR" --fmt fitq_t3 --group 64 --no-fwht
  --q3-refit hybrid --q3-qronos "$QRONOS_DIR"
  --trunk-w4 --head-w4 --q4-refit
  --expert-keep-list "$KEEP_LIST" --mtp-keep-list "$MTP_LIST"
  --external-min-bytes 2000000000 --external-mirror "$ENGRAM_DIR"
  --threads "$THREADS" --metrics none
)
env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 "$PACKER" "${args_cpu[@]}" --out "$OUT_DIR" --verify-index 2>&1 | tee "$OUT_DIR/verify-index.log"

for f in config.json tokenizer.json tokenizer_config.json encoding; do
  [[ -e "$SOURCE_DIR/$f" ]] && ln -sfnT "$SOURCE_DIR/$f" "$OUT_DIR/$f"
done
[[ -f "$ENGRAM_HASH" ]] && ln -sfnT "$ENGRAM_HASH" "$OUT_DIR/engram_hash_tables.bin"
[[ -f "$SHORTLIST" ]] && cp "$SHORTLIST" "$OUT_DIR/dspark_shortlist_32k.bin"
touch "$OUT_DIR/PACK_VERIFIED"
echo "GIGA 6,248E FITQ t3/32 PACK VERIFIED: $OUT_DIR"
