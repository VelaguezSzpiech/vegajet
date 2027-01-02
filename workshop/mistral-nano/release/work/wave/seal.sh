#!/bin/bash
set -euo pipefail
prefix=$(awk '/^prefix snapshot loaded / {print $NF; exit}' restore.log)
[[ -s $prefix && -O $prefix && -s fixture.json && -s cold.json ]]
grep -q '^exact restart PASS 32' restore.log
grep -q '^cards released .* 0 errors$' restore.log
sha256sum fixture.json cold.json "$prefix" >fixture.sha256.tmp
mv fixture.sha256.tmp fixture.sha256
python3 -IB $HOME/local-ai/staged/gpuq-thermal-policy/check_fixture.py
