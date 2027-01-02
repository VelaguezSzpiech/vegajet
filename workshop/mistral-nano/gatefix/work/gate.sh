#!/bin/sh
# gate.sh BUILD_DIR [NAMEFILTER]
for f in $1/*${2:-}*.co; do python3 -B /srv/dev-bulk/builds/m5n/neon220/src/tools/vj_strict_gate.py "$f" --max-vgpr 48 2>&1 | grep -E "^vj_|rror"; done
