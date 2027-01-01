#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Stage Hy4.1 Flash server assets and compile shared Layer 1/2 spine into OUT_DIR.
set -euo pipefail
OUT="${1:?usage: build_hy41.sh OUT_DIR}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$OUT"
for f in hy41_serve.py hy41_text.py chat_template.jinja guarded.py test_text.py page.html; do
  if [[ -f "$REPO/tools/hy41/$f" ]]; then
    cp -f "$REPO/tools/hy41/$f" "$OUT/$f"
  fi
done
cp -f "$REPO/tools/thermal_process.py" "$OUT/thermal_process.py"
python3 -m py_compile "$OUT/thermal_process.py" "$OUT/hy41_serve.py" "$OUT/hy41_text.py" "$OUT/guarded.py" "$OUT/test_text.py"
echo "OK: Hy4.1 Flash server assets staged and verified in $OUT"
