#!/bin/bash
# Payload only. No queue/guard access here; invoke via ../../card.sh from work.
set -euo pipefail
: "${VJ_ALLOW_GPU:?card.sh required}"
: "${GPUQ_CARDS:?card.sh required}"
O=/srv/dev-bulk/builds/hy41/flow/layer
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
exec "$O/probe" "$O/mod"
