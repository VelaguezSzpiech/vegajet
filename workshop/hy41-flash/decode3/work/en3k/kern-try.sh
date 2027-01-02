#!/bin/bash
# kern.sh MODULE...   builds the modules of this branch into en3k/mod/mod
cd /srv/dev-bulk/builds/hy41/decode3/w-en3k; export TMPDIR=/srv/dev-bulk/builds/hy41/decode3/en3k
for m in "$@"; do OUT=$TMPDIR/try ONLY=$m /srv/dev/projects/hy41-flash/light.sh bash tools/hy41_ffn_build.sh kernels 2>&1 | tr -s ' ' | grep -o "error.*\|name: [^ ]*\|spill_count: [0-9]*\|vgpr_count: [0-9]*" | paste -sd' '; done; sha256sum $TMPDIR/try/mod/*.hsaco
