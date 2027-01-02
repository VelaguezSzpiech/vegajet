#!/usr/bin/env bash
set -euo pipefail
pair() {
  local p
  for p in "$@"; do
    if [[ -f ../repo/$p ]]; then
      diff -u --label "a/$p" --label "b/$p" "../repo/$p" "src/$p" || test $? = 1
    else
      diff -u --label /dev/null --label "b/$p" /dev/null "src/$p" || test $? = 1
    fi
  done
}
pair core/vjpack_manifest.hpp core/vm_weight_upload.cpp core/ds41_mtp_overlay.hpp tests/test_mtp_overlay.cpp >patches/0002-mtp-runtime-overlay.patch
pair ops/kernels/vj_ds41_verify_{gu_compact.hip,gu_m12_compact.hip,pmc_gu12.hiph,down_v5.hip} tests/test_pmc_staging.cpp >patches/0003-pmc-active-owner-staging.patch
check=$(mktemp -d "$PWD/tmp/check.XXXXXX")
for p in $(cd src && find . -type f); do
  if [[ -f ../repo/$p ]]; then mkdir -p "$check/$(dirname "$p")"; cp "../repo/$p" "$check/$p"; fi
done
for f in patches/*.patch; do
  (cd "$check"; git apply --check "$OLDPWD/$f" && git apply "$OLDPWD/$f")
done
diff -qr src "$check"
echo 'PASS: patch application + byte comparison'
python3 -B gate.py
mkdir -p hsaco
cp candidate/*.hsaco hsaco/
sha256sum patches/*.patch hsaco/*.hsaco tmp/upload.o >SHA256SUMS
sha256sum -c SHA256SUMS
