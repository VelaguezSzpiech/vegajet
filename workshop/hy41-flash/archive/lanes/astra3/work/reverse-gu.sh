#!/bin/bash
# Pass one module per changed format. No recompilation; retain original logs.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} != inner ]]; then exec ../../light.sh bash reverse-gu.sh inner "$@"; fi
shift
export OPENBLAS_NUM_THREADS=1 HY_BUILDS=/srv/dev-bulk/builds/hy41 ROW_ORDER=3210
for v in "$@"; do
  [[ $v =~ ^g[0-9]{3,4}$ ]] || exit 2
  f=${v:1:2}
  for arm in gbase$f "$v"; do
    python3 -B ../src/tools/hy41_climb_gu.py "$arm" "$f" 2>reverse-"$arm".log
  done
done
python3 -B ../src/tools/hy41_climb_bundle.py "$@"
