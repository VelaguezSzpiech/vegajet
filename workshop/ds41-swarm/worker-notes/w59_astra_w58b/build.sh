#!/usr/bin/env bash
set -eu
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 MAKEFLAGS=-j2 CCACHE_NOHASHDIR=1 CCACHE_BASEDIR=/srv
cd "$(dirname "$0")"
root=/srv/dev-bulk/vj-ds41-swarm
export PATH="$root/bin:$PATH"
for src in "$@"; do
  name=$(basename "$src" .hip); out=/dev/shm/$name.hsaco
  if [[ $src == ../repo/* ]]; then out=/dev/shm/astra59_ref_$name.hsaco; fi
  echo "$src"
  status=0
  nice -n 15 bash "$root/bin/flock_wrap.sh" python3 "$root/fast_lab/fast_compile_gate.py" --json --max-vgpr 40 "$src" "$out" > "$name.json" || status=$?
  python3 -c 'import json,sys; j=json.load(open(sys.argv[1]));print(j["status"],j["errors"]); [print(*(k[m] for m in "name vgpr sgpr lds scratch text x4_per_wait vmem_x4 vmcnt0_waits hazards".split())) for k in j["kernels"]]' "$name.json"
  if [[ $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$name.json") == COMPILE_FAIL ]]; then exit 1; fi
  nice -n 15 python3 "$root/repo/tools/vj_strict_gate.py" --audit "$out" > "$name.audit" 2>&1 || status=$?
  readelf -SW "$out" | grep ' \.text '
  head -12 "$name.audit"
  if [[ $status != 0 ]]; then exit "$status"; fi
  if [[ $src != ../repo/* ]]; then cp "$out" "$name.hsaco"; fi
done
