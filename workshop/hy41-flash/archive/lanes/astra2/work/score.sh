#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export ROOT=${ROOT:-/srv/dev-bulk/builds/hy41/astra2/d6476e8ccf61}
sim_guard() { PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c "$1"; }
if [ "${2:-}" != locked ]; then
 # The wait for a heavy slot can outlast the gap between GPU runs.
 while :; do
  sim_guard 'import card; card.wait_for_cards()'
  if ../../heavy.sh ./score.sh "$1" locked; then exit 0; else rc=$?; fi
  [[ $rc == 75 ]] || exit "$rc"
 done
fi
sim_guard 'import card, sys; sys.exit(75 if card.cards_busy() else 0)'
v=$1; B=/srv/dev-bulk/builds/hy41/astra2; o=$B/$v; R=/opt/rocm-6.4.1; f=$o/vj_hy41_lin_query.hsaco
if [[ $v == g5-* ]]; then
 IFS=- read -r tag mode tiles <<< "$v"
 bash g5build.sh "$mode" >&2
 exec python3 -B g5score.py "$mode" "$tiles"
fi
if [[ $v == s6-* ]]; then
 IFS=- read -r tag mode win sparse <<< "$v"
 bash s6build.sh "$mode" >&2
 exec bash s6score.sh "$mode" "$sparse" --window "$win"
fi
if [[ $v == v2-* ]]; then
 # Single-symbol variants outside the shifted core. The gate placement delta
 # is charged once from the current three-rank live replay.
 case ${ISOLATED:?set OLD<NEW=HSACO} in vj_hy41_lin_qk_t\<*|vj_hy41_q8s_one_l16\<*|vj_hy41_q8s_one_l8\<*|vj_hy41_q8s_val_t\<*) ;; *) exit 2;; esac
 bash replay.sh "$v" --score-v2 --isolated "$ISOLATED" >&2
 python3 -B - "$ROOT" "$v" <<'PY'
import json,sys,pathlib
root=pathlib.Path(sys.argv[1]);s=json.loads((root/'live.json').read_text());r=json.loads((root/sys.argv[2]/'results-v2.json').read_text())
assert r['version']==s['version'] and r['dump']==s['dump'] and s['ranks']==3 and s['pos']==100
print('%.3f'%max(x+d for x,d in zip(r['scores'],s['early_delta_us']['32'])))
PY
 exit
fi
if [[ $v == live ]]; then
 bash gate-replay.sh --summary "$ROOT/live.json" 32 | awk '/^SCORE 32 / {print $3;found=1;next} {print > "/dev/stderr"} END {exit !found}'
 exit
fi
if [[ $v == c4-* ]]; then
 bash c4build.sh "$v" >&2
 exec python3 -B c4score.py "$v"
fi
if [[ $v == early* ]]; then
 bash gate-replay.sh "${v#early}" | awk '/^SCORE / && $2!=0 {print $3;found=1;next} {print > "/dev/stderr"} END {exit !found}'
 exit
fi
if [[ $v != base ]]; then
 if [[ $v == out-* ]]; then python3 -B outgen.py "$v"; elif [[ $v == val3-* ]]; then python3 -B vgen.py "$v"; else python3 -B gen.py "$v"; fi
 src=../src/ops/kernels/vj_hy41_lin_query.hip
 case $v in out-*) src=$o/vj_hy41_q8s_attn.hip; f=${src%.hip}.hsaco;; qk*) src=$o/vj_hy41_trips2.hip; f=${src%.hip}.hsaco;; val*) src=$o/vj_hy41_trips.hip; f=${src%.hip}.hsaco;; esac
 export ROCM_PATH=$R TMPDIR=$o
 "$R/bin/hipcc" --genco --no-gpu-bundle-output --offload-arch=gfx906 -O3 -I"$o" -I../src -fuse-cuid=none -std=c++17 -ffp-contract=off -x hip "$src" -o "$f" >&2
 "$B/../draft2/eng18/hsaco_gate" "$f" >&2
 python3 -B ../src/tools/hy41_hazard_check.py "$f" >&2
 if ! python3 -B ../src/tools/hy41_barrier_check.py "$f" > "$o/barriers"; then echo 'barrier checker FAIL (also eng18); CPU research only, not for release' >&2; fi
 cat "$o/barriers" >&2
 mkdir -p "$ROOT/$v"
 cp "$f" "$ROOT/$v/"
 if [[ $v == out-* ]]; then cp "$o/vj_hy41_trips2.hsaco" "$ROOT/$v/"; fi
fi
if [[ $v == val3-* ]]; then
 bash replay.sh "$v" >&2
 exec python3 -B vscore.py "$v"
fi
exec bash replay.sh "$v"
