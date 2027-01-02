#!/bin/bash
# sums.sh DIR  writes SHA256SUMS as the runtime expects it
cd "$1" && for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
