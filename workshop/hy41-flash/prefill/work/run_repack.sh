#!/bin/bash
# run_repack.sh NAME (-p SLUG | -m LABEL)   ONLY THE COORDINATOR starts this. One card, no model: every matrix that prefill and decode want in different orders, of seven layers (experts 76 a layer, all formats; all Q8 matrices, joined
# ones, routers; real weights) to the order of the decode engine and back, in place. Hashes, bytes, gaps, planted swaps, both ways timed on their own. Rule in the program: one way under 0.5 s for a whole card.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/repack; n=${1:-}; L=$W/cards/$n.log
[[ $n =~ ^repack-[a-z0-9-]+$ && ${2:-} =~ ^-[pm]$ && -n ${3:-} ]] || { echo "run_repack.sh repack-NAME -p SLUG | -m LABEL"; exit 2; }; [ ! -e $W/NO-CARDS ] || { cat $W/NO-CARDS; exit 4; }; [ ! -e $L ] || { echo "$n exists already"; exit 2; }
(cd / && sha256sum -c --quiet $O/SHA256SUMS.probe) || { echo "probe, modules or data changed"; exit 3; }; python3 -B $W/modcheck_repack.py check $R/prefill/src-draft $O/mod || exit 3
grep -q '^SIM PASS 85 parts' $O/sim-parts.log && grep -q "^$(sha256sum < $O/repack_probe | cut -c1-64) " $O/sim-parts.log || { echo "no passed simulation of this build"; exit 3; }
ras() { for f in /sys/bus/pci/devices/<pci-0c>/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; }; a=$(ras); [ "$(wc -w <<<"$a")" = 4 ] || { echo "RAS counters not readable"; exit 3; }
rc=0; EXPECT=; VJ_LANE=prefill $R/card.sh -c 0 -t 90 "$2" "$3" -d "Hy4.1: rearrange the weights of a few layers on one card from the order for reading prompts to the order for writing, and back, and check every byte" $n -- env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/repack_probe $O/mod --data $O/parts76.bin --rounds 5 || rc=$?
b=$(ras); printf '%s\t%s\tcard=0\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv; [ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged, rc=$rc"
[ ! -e $L ] || { grep -hE '^(CHECK|DERIVED|RULE|REPACK|FATAL)' $L; ! grep -q '^RULE.*NO TIMES' $L || { echo "no times: not a result"; exit 8; }; }; exit $rc
