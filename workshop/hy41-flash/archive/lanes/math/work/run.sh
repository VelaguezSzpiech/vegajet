#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/math/work
B=/srv/dev-bulk/builds/hy41/math
[ "$(grep -c 'golden result_norm.* ok' $B/emu.log)" = 18 ]
! grep -q 'FAIL' $B/emu.log || exit 1
grep 'CPU plans and address guards PASS' $B/obj.log
[ "$(grep -c '  PASS(' $B/hs.log)" = 11 ]
(cd $B; while read -r h size f; do [ "$(stat -c%s "$f")" = "$size" ]; echo "$h  $f"|sha256sum -c -; done <SHA256SUMS)
# Historical entry point: head1 has run, and the current gap alone no longer qualifies.
if [ -e cards/head1.log ]; then echo 'Do not repeat head1; bundle new variants with a fresh proof.' >&2; exit 1; fi
VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 ../../card.sh -p math-screen -t 45 -d 'Checks if screening the vocabulary before recomputing the top scores gives identical choices faster on three real examples.' "$1" -- env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 bash -c 'cd "$1" && exec ./probe --gpu' _ "$B"
