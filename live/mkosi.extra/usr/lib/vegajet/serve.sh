#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Node server launcher, run by vegajet-serve.service.
#
# `vegajet serve` takes the model as a positional argument, and the node config
# file carries only host/port/log_level (core/config.cpp) -- but the image never
# ships weights, so the model path cannot be baked in at build time. This wrapper
# resolves it at start time: $VEGAJET_MODEL when the owner pinned one, otherwise
# the newest model dropped into VEGAJET-DATA/models.
#
# Loopback only, by design. LAN exposure is an explicit owner drop-in (README).

set -euo pipefail

STATE=${VEGAJET_STATE:-/var/lib/vegajet}
BIN=${VEGAJET_BIN:-/usr/bin/vegajet}
MODELS="$STATE/models"

model=${VEGAJET_MODEL:-}
if [ -z "$model" ]; then
    model=$(ls -1t "$MODELS"/*.GGUF 2>/dev/null | head -n1 || true)
fi

if [ -z "$model" ]; then
    # Not a failure: a freshly flashed stick has no weights yet. Exit 0 so
    # Restart=on-failure does not spin the unit every RestartSec until a model
    # lands; `systemctl restart vegajet-serve` picks it up afterwards.
    echo "vegajet-serve: no model in $MODELS -- copy one there, then: systemctl restart vegajet-serve" >&2
    exit 0
fi

echo "vegajet-serve: model=$model config=$STATE/vegajet.toml"
exec "$BIN" serve "$model" \
    --config "$STATE/vegajet.toml" \
    --host 127.0.0.1 --port 8080
