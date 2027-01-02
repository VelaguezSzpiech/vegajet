#!/bin/bash
# run_cards.sh NAME   ONLY THE COORDINATOR starts this. One load: whole prefill at 64 rows, today's exchange against the relay. Prints the RAS counters before and after and the verdict by the keep rule.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/relay; n=${1:?name of the run}; . $R/decode3/work/relay/args.sh; relay_args $O/mod
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "engine folder does not match its sums"; exit 6; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); cd $R/${VJ_LANE:-decode3}/work && $R/card.sh -c 0,1,2 -t 150 -m exact -d "Hy4.1 prefill: read 768 prompt tokens on the whole model with two ways of adding results between the cards, compare speed and every stored bit" $n -- \
  $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}"; rc=$?; b=$(ras)
echo "RAS before $a"; echo "RAS after  $b"; ok=1; [ "$a" = "$b" ] || ok=0
python3 -B $R/decode3/work/relay/verdict.py $R/${VJ_LANE:-decode3}/work/cards/$n.log $rc $ok
