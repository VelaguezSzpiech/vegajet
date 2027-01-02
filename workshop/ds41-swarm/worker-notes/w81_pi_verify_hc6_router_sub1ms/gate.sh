#!/bin/bash
# usage: gate.sh <hsaco...>  (repo strict gate with repo build-gpu binaries + abi map)
set -euo pipefail
R=/srv/dev-bulk/vj-ds41-swarm/repo
python3 -B "$R/tools/vj_strict_gate.py" --max-vgpr 40 --max-lds 12288 \
  --gate-bin-dir "$R/build-gpu" --kernarg-map "$PWD/abi.map" \
  --src "$PWD/stage/ops/kernels" "$@"
