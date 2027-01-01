#!/usr/bin/env bash
set -u
cd /srv/dev/projects/ds41-iq1m/flow/work
for pair in 1 2 3; do
  for f in 0 1; do
    echo "=== PAIR=$pair FUSE_WAIT=$f ==="
    VJ_FLOW_FUSE_WAIT=$f ./iq_flow_m6_probe_v10 --tp3 joined_flowm6_v10 --chain || exit 1
  done
done
