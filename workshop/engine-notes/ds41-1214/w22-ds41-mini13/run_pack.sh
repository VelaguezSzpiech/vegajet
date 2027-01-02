#!/usr/bin/env bash
# CPU-only hard gate on ds41-mini13 using w16's fixed vj_fp8_pack.
set -euo pipefail
WORK=/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13
BIN=/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/build-cpu/vj_fp8_pack
AUDIT=/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/build-cpu/vj_scale_audit
SRC=$MNT/h/LocalAI/ds41-mini13/source
PACK=$MNT/h/LocalAI/ds41-mini13/pack-b-w4
FLAGS=(--recipe b --trunk-w4 --keep-fraction 5/12
       --expert-keep-list "$WORK/keep160.json" --threads 8)

echo "== scale audit ==" | tee "$WORK/scale_audit.log"
"$AUDIT" "$SRC" 2>&1 | tee -a "$WORK/scale_audit.log"
echo "scale_audit rc=${PIPESTATUS[0]}" | tee -a "$WORK/scale_audit.log"

echo "== pack write ==" | tee "$WORK/pack_write.log"
"$BIN" "$SRC" --out "$PACK" "${FLAGS[@]}" 2>&1 | tee -a "$WORK/pack_write.log"
echo "pack_write rc=${PIPESTATUS[0]}" | tee -a "$WORK/pack_write.log"

echo "== write index ==" | tee "$WORK/pack_index.log"
"$BIN" "$SRC" --out "$PACK" "${FLAGS[@]}" --write-index 2>&1 | tee -a "$WORK/pack_index.log"
echo "pack_index rc=${PIPESTATUS[0]}" | tee -a "$WORK/pack_index.log"

echo "== verify index ==" | tee "$WORK/pack_verify_index.log"
"$BIN" "$SRC" --out "$PACK" "${FLAGS[@]}" --verify-index 2>&1 | tee -a "$WORK/pack_verify_index.log"
echo "verify_index rc=${PIPESTATUS[0]}" | tee -a "$WORK/pack_verify_index.log"

echo "== verify pack ==" | tee "$WORK/pack_verify.log"
"$BIN" "$SRC" --out "$PACK" "${FLAGS[@]}" --verify-pack 2>&1 | tee -a "$WORK/pack_verify.log"
echo "verify_pack rc=${PIPESTATUS[0]}" | tee -a "$WORK/pack_verify.log"
