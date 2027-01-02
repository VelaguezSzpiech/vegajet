#!/bin/bash
# step.sh CARD ROWS NAME SEC -- COMMAND...   Card run of lane prefill under UPDATE 4 of COMMON.md (owner's "step by step").
# CARD 0 = <pci-0c>, 2 = <pci-48>; card 1 (<pci-45>) only below 64 rows. A size of 64 or more needs the half size passed on both cards
# and a CPU address proof (work/proof-ROWS.ok). RAS counters of all cards before and after go to work/RAS.tsv; any rise closes the lane.
W=/srv/dev/projects/hy41-flash/prefill/work; c=$1; r=$2; n=$3; s=$4; [ "$5" = -- ] || { sed -n 2,4p $0; exit 2; }; shift 5
[[ $c =~ ^[012]$ && $r =~ ^[0-9]+$ ]] || exit 2; [ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
if [ $r -ge 64 ]; then
  [ $c != 1 ] || { echo "card 45 is closed for 64 rows or more"; exit 3; }
  [ -e $W/proof-$r.ok ] || { echo "no CPU address proof for $r rows"; exit 3; }
  if [ $r -gt 64 ]; then for k in 0 2; do grep -qP "^PASS\t$k\t$((r/2))\t" $W/STEPS.tsv 2>/dev/null || { echo "$((r/2)) rows have not passed on card $k"; exit 3; }; done; fi
fi
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
sum() { grep -oE '(ue|ce|de):[0-9]+' <<<"$1" | cut -d: -f2 | paste -sd+ | bc; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
VJ_LANE=prefill $W/../../card.sh -c $c -t $s $n -- "$@"; rc=$?; b=$(ras)
printf '%s\t%s\tcard=%s\trows=%s\trc=%s\tbefore=%s\tafter=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $c $r $rc "$(sum "$a")" "$(sum "$b")" "$b" >> $W/RAS.tsv
if [ "$a" != "$b" ]; then echo "RAS counters changed after $n (card $c, $r rows): $b" | tee $W/NO-CARDS; exit 9; fi
if gpuq status | grep -q 'closed'; then echo "gpuq closed after $n (card $c, $r rows)" | tee $W/NO-CARDS; exit 9; fi
echo "RAS unchanged, sum $(sum "$b")"; [ $rc = 0 ] && printf 'PASS\t%s\t%s\t%s\n' $c $r $n >> $W/STEPS.tsv; exit $rc
