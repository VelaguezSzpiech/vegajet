#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1
for f in hsaco/*.hsaco; do
 n=${f##*/}; k=${n%.hsaco}; s=ops/kernels/$k
 case $k in
 *macro*) opts='--kernarg-map ops/kernels/vj_ds41_verify_macro.abi';;
 *woa*) opts='--abi-header ops/kernels/vj_ds41_verify_gu_woa_v3.hpp';;
 *ar_post*) opts="--no-atomics --abi-header ops/kernels/vj_ds41_verify_ar_post_split.hpp --src $s.hpp";;
 *dense*) opts='--kernarg-map ops/kernels/vj_ds41_verify_sol_v2.abi';;
 esac
 python3 ../repo/tools/vj_strict_gate.py --gate-bin-dir ../repo/build-gpu --max-vgpr 40 --max-lds 12288 --src $s.hip $opts "$f"
 size -A "$f" | awk '$1==".text"{print "module text:",$2;ok=$2<=16384}END{exit !ok}'
 /opt/rocm/llvm/bin/llvm-readelf -n "$f" >tmp/$k.notes
 if grep -E '\.(sgpr_spill_count|vgpr_spill_count|private_segment_fixed_size): +[1-9]' tmp/$k.notes; then exit 1;fi
 cmp before/$n ../repo/build-gpu/hsaco/$n
 echo "baseline matches build-gpu/hsaco/$n"
done
git diff --check
git diff >verify_trunk_40vgpr.patch
git -C ../repo apply --check "$PWD/verify_trunk_40vgpr.patch"
echo 'patch check passed'
python3 - <<'PY'
import hashlib,pathlib
files=sorted(pathlib.Path('hsaco').glob('*.hsaco')); assert len(files)==5
pathlib.Path('SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()} {f.stat().st_size} {f.name}\n' for f in files))
PY
