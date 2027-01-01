#!/usr/bin/env bash
# Fetch Unsloth Dynamic v3.1 UD-IQ2_XS (Qwen3.8-Flash-Next) with parallel HTTP ranges written in place, then verify
# every shard against the Hugging Face LFS sha256. Re-running skips shards whose hash already matches.
# Usage: scripts/fetch_ud_iq2xs.sh [dest_dir]   (default $HOME/LocalAI-models/flash-next-ud-iq2xs)
set -euo pipefail
DEST=${1:-$HOME/LocalAI-models/flash-next-ud-iq2xs}
REV=084c631ac221016019d6e0a863afe92d90edd3b0
BASE="https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/$REV/UD-IQ2_XS"
PARTS=8
# name size sha256
SHARDS=(
  "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf 10946618 91e8dc8f1428ce25d48fd1f711e4bf1f42215c5bac0f32eeb5608e6ec7ae91e9"
  "Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf 47021008288 11a67c82f54a9edf683d6b708062de78d803921a18a6cb2bf1dd55949b4ef9bd"
  "Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf 28800138432 05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6"
)
mkdir -p "$DEST"
for row in "${SHARDS[@]}"; do
  read -r name size sha <<<"$row"
  f="$DEST/$name"
  if [[ -f $f && $(stat -c %s "$f") == "$size" && -f $f.ok ]]; then echo "skip $name (verified)"; continue; fi
  echo "$(date -u +%FT%TZ) fetch $name ($size B)"
  truncate -s "$size" "$f"
  chunk=$(( (size + PARTS - 1) / PARTS )); pids=()
  for ((i = 0; i < PARTS; i++)); do
    start=$(( i * chunk )); end=$(( start + chunk - 1 )); (( end >= size )) && end=$(( size - 1 ))
    (( start > end )) && continue
    ( curl -sSL --fail --retry 5 --retry-delay 10 -r "$start-$end" "$BASE/$name" \
        | dd of="$f" bs=4M oflag=seek_bytes seek="$start" conv=notrunc status=none ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  echo "$(date -u +%FT%TZ) verify $name"
  got=$(sha256sum "$f" | cut -d' ' -f1)
  if [[ $got != "$sha" ]]; then echo "SHA MISMATCH $name: $got" >&2; exit 1; fi
  touch "$f.ok"; echo "$(date -u +%FT%TZ) ok $name"
done
echo "ALL SHARDS VERIFIED in $DEST"
