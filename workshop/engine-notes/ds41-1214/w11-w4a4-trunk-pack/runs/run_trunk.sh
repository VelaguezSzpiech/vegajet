#!/bin/bash
# usage: run_trunk.sh TWIN  -> packs baseline and --trunk-w4 (recipe b), index + verifies both
W=/srv/dev-bulk/builds/vj-ds41-1214/w11-w4a4-trunk-pack; B=$W/build-cpu/vj_fp8_pack; cd $W
for t in "$@"; do for mode in base w4; do
  fl=""; [ $mode = w4 ] && fl="--trunk-w4"; d=runs/$t-$mode; rm -rf $d
  nice -n 10 $B $t --recipe b $fl --out $d --metrics full --stride 1 --threads 4 > runs/$t-$mode.pack.log 2>&1 || echo "FAIL pack $t $mode"
  nice -n 10 $B $t --recipe b $fl --out $d --write-index > runs/$t-$mode.idx.log 2>&1 || echo "FAIL idx"
  nice -n 10 $B $t --recipe b $fl --out $d --verify-index > runs/$t-$mode.vidx.log 2>&1 || echo "FAIL vidx"
  nice -n 10 $B $t --recipe b $fl --out $d --verify-pack --wx --stride 1 > runs/$t-$mode.verify.log 2>&1 || echo "FAIL verify"
done; done; echo done
