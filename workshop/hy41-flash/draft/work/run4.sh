#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/work
b=/srv/dev-bulk/builds/hy41/draft
for f in emu.log addr.log; do grep -qx PASS "$f" || exit 1; done
for f in wide split; do bash gate.sh "$f"; done
for f in mm_probe attn_probe; do test -x "$b/$f"; done
export VJ_LANE=draft VJ_VRAM_KERNARG=1
../../card.sh -d 'Checks whether reading eight or sixteen weight rows together and dividing the history between workers makes seven draft predictions faster without changing their accuracy.' mm4-attn2 -- env VJ_VRAM_KERNARG=1 bash -ec 'cd "$1"; ./mm_probe wide.hsaco 8; ./mm_probe wide.hsaco 16; ./attn_probe split.hsaco split' _ "$b"
