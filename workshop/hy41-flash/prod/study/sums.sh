#!/bin/bash
# sums.sh DIR..   SHA256SUMS as the engine wants it: <sha256> <bytes> <path>
for d in "$@"; do (cd $d && for f in *.hsaco; do echo "$(sha256sum < $f | cut -d' ' -f1) $(stat -Lc %s $f) $f"; done > SHA256SUMS); done
