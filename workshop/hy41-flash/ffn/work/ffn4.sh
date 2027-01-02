#!/bin/bash
# Payload only. Queue after ffn3 exits and ab4, rank4, real4 logs pass.
set -eu
O=/srv/dev-bulk/builds/hy41/ffn/next
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
exec "$O/hy41_ffn_probe_ab" --alternate "$O/mod" "$O/join/mod"
