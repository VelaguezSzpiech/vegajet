#!/bin/bash
# chain-few1b.sh BUILDLOG   check on the CPU (chain-few1.sh), then the loop and the card run few1
cd /srv/dev/projects/hy41-flash/draft2/work; ./chain-few1.sh $1 || exit 9
grep -qE 'FAIL|DIFFERENT' few1-check.log && { echo "check log not clean"; exit 9; }
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-300; }
[ "$(grep -c '^MEASURED COPY' few1-check.log)" -ge 1 ] || { echo "no copied rounds in the check"; exit 9; }
exec ./trace3-run.sh trace3
