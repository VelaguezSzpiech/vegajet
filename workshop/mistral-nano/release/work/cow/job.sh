#!/bin/bash
set -euo pipefail
gpuq verify
dir=$PWD
if [[ -e probe-rows ]]; then export M5N_PROBE_ROWS="$PWD/../cow/prompts.bin"; fi
cd ../full
prefix=/srv/ai/work/m5n-250k/$(basename "$(tail -1 ../wave/fixture.sha256|awk '{print $NF}')")
python3 -B ../../src/tools/m5n/nano.py serve --swarm --metrics --share-prefix --retain-two --wide-verify --archive "$prefix" --draft-map ../wave/freq64.ids --engine "$dir/vj_m5n_engine" --depth "${1:-1}" &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for i in {1..265}; do
 kill -0 "$server"
 if curl -sf http://127.0.0.1:8137/v1/models >/dev/null; then
   python3 -Bu ../cow/bench.py restore
   exit
 fi
 sleep 1
done
exit 1
