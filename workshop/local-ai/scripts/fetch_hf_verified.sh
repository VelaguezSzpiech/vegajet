#!/usr/bin/env bash
# Resumable, verified Hugging Face download at a pinned revision.
# Usage: scripts/fetch_hf_verified.sh <repo> <revision> <dest_dir> <file>:<size>:<sha256> [...]
# Each file downloads with `curl -C -` (resume after any interruption, kill or reboot: just re-run),
# is size-checked and sha256-verified, and gets <file>.ok when good. Re-running skips verified files.
set -euo pipefail
REPO=$1 REV=$2 DEST=$3; shift 3
mkdir -p "$DEST"
for spec in "$@"; do
  IFS=: read -r name size sha <<<"$spec"
  f="$DEST/$name"
  if [[ -f $f.ok ]]; then echo "skip $name (verified)"; continue; fi
  url="https://huggingface.co/$REPO/resolve/$REV/$name"
  for attempt in 1 2 3 4 5 6 7 8; do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    (( have == size )) && break
    echo "$(date -u +%FT%TZ) fetch $name from byte $have of $size (attempt $attempt)"
    curl -sSL --fail -C - -o "$f" "$url" || { echo "curl exit $?, retrying in 15 s"; sleep 15; }
  done
  [[ $(stat -c %s "$f") == "$size" ]] || { echo "SIZE MISMATCH $name" >&2; exit 1; }
  echo "$(date -u +%FT%TZ) verify $name"
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [[ $got == "$sha" ]] || { echo "SHA MISMATCH $name: $got (delete it and re-run)" >&2; exit 1; }
  touch "$f.ok"; echo "$(date -u +%FT%TZ) ok $name"
done
echo "ALL FILES VERIFIED in $DEST"
