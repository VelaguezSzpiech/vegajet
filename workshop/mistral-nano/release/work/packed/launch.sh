#!/bin/bash
set -eu
gpuq verify
if [[ $M5N_MEASURE != pi && $M5N_MEASURE != suite ]]; then exec bash job.sh; fi
cd ../full
python3 -B ../../src/tools/m5n/nano.py serve --swarm --independent --metrics --wide-verify --draft-map ../wave/freq64.ids --engine "$M5N_PRIVATE/../vj_m5n_engine" --depth "$1" &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for i in {1..260}; do
 kill -0 "$server"
 if curl -sf http://127.0.0.1:8137/v1/models >/dev/null; then
    python3 -Bu ../packed/pi.py
    exit
 fi
 sleep 1
done
exit 1
