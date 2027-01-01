#!/usr/bin/env bash
# 3-column manifest of the drop-in objects: <sha256> <bytes> <name>
set -euo pipefail
cd "$(dirname "$0")/hsaco"
for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$(stat -c %s "$f")" "$f"; done > ../SHA256SUMS
cat ../SHA256SUMS
