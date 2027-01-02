#!/usr/bin/env bash
# Regenerate everything offline: kernels + audit + CPU emulation parity + torch parity + docs.  No GPU is touched.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"; cd "$W"
PY=$HOME/venvs/hfconvert/bin/python
./build.sh emu
$PY test_dspark_parity.py | tee build/parity.log
$PY -I make_docs.py "$W"
