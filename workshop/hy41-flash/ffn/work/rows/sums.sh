#!/bin/bash
cd ${1:-/srv/dev-bulk/builds/hy41/ffn/rows/mod}; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
