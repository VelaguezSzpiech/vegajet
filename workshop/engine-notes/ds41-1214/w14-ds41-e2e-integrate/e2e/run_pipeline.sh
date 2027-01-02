#!/usr/bin/env bash
# score (w7) -> pack (w11 --trunk-w4) -> validate. Offline, CPU only.
set -euo pipefail
E=$(cd "$(dirname "$0")" && pwd); W=$E/..; CK=$E/tiny-ds41-1214-full; OUT=$E/tiny-ds41-1214-full.vjpack
[ -f $CK/model.safetensors.index.json ] || python3 -I $E/gen_tiny_ds41_full.py $CK
python3 -I - <<PY
import numpy as np
r=np.random.default_rng(7); n=2000
np.save("$E/calib_tokens.npy", r.integers(3,512,size=n).astype(np.int32))
np.save("$E/calib_domains.npy", (np.arange(n)*5//n).astype(np.uint8))
PY
nice -n 10 python3 -I $W/src/tools/ds41/score_ds41_from_calib.py $CK --tokens $E/calib_tokens.npy --domains $E/calib_domains.npy --keep 10 --out $E/tiny.keep10.vjscore 2>&1 | tee $E/score.log | tail -15
rm -rf $OUT
P="nice -n 10 ${PACK:-$W/build-cpu/vj_fp8_pack} $CK --recipe b --trunk-w4 --expert-keep-list $E/tiny.keep10.vjscore --out $OUT"
$P --metrics full --stride 1 --threads 4 > $E/pack.log 2>&1
$P --write-index > $E/pack_idx.log 2>&1
$P --verify-index > $E/pack_vidx.log 2>&1
$P --verify-pack --wx --stride 1 > $E/pack_verify.log 2>&1
for f in pack.log pack_idx.log pack_vidx.log pack_verify.log; do echo "== $f"; tail -n 4 $E/$f; done
