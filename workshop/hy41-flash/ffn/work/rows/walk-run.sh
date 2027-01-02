#!/bin/bash
# walk-run.sh   card run: ffn_in for k rows with the live walk (walk12) against lane12, lane12's Q8 part and router alone, then expert down IQ3_XXS for k rows. One card, inside card.sh.
B=/srv/dev-bulk/builds/hy41/ffn; F=$B/rows/run-walk; (cd $F && sha256sum --quiet -c ALL.sha256) || exit 3; export VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 ITERS=100
ONLY="ffn_in/w ffn_in/8 ffn_in/r" KS=1234 timeout 40 $F/probe $B/join/mod-next $F/mod $B/rows/real14.bin || exit $?
exec timeout 40 $F/down_probe $B/join/mod-next $F/down $B/rows/down5.bin
