#!/bin/bash
set -eu
gpuq verify
python3 -B ../../src/tools/m5n/nano.py serve --swarm --metrics --share-prefix --retain-two --draft-map "$PWD/freq64.ids" --engine "$PWD/vj_m5n_engine" &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for i in {1..240}; do
  kill -0 "$server" || exit 1
  if curl -sf http://127.0.0.1:8137/v1/models >/dev/null; then
    python3 -Bu full.py
    exit
  fi
  sleep 1
done
exit 1
