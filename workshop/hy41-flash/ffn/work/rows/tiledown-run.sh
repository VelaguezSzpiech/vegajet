#!/bin/bash
# tiledown-run.sh   card run: ffn_in for k rows, three waves per group (lane12) against tiles (tile12), then expert down for k rows. One card, inside card.sh. The second program starts only if the first is right.
B=/srv/dev-bulk/builds/hy41/ffn; F=$B/rows/run-tiledown; (cd $F && sha256sum --quiet -c ALL.sha256) || exit 3; export VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 ITERS=100
ONLY="ffn_in/t" KS=1234 timeout 40 $F/probe $B/join/mod-next $F/mod $B/rows/real14.bin || exit $?
exec timeout 40 $F/down_probe $B/join/mod-next $F/down $B/rows/down24.bin $B/rows/down12.bin
