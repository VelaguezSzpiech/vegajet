#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp PATH=/srv/dev/opt/therock-7.12/lib/llvm/bin:$PATH PYTHONDONTWRITEBYTECODE=1
exec 9</tmp/vj-compile-0.lock
flock 9
for k in "$@"; do
 src=$k; flags=(); abi=m12
 case $k in
 verify_woa_v3_m12) src=verify_woa_v3; flags=(-DVJ_VERIFY_M12);;
 verify_pmc_down12) src=verify_down_v5; flags=(-DVJ_VERIFY_PMC -DVJ_VERIFY_M12); abi=pmc;;
 verify_pmc_gu12) src=verify_gu_m12_compact; flags=(-DVJ_VERIFY_PMC); abi=pmc;;
 esac
 bash ../fast_lab/compile_hsaco.sh ops/kernels/vj_ds41_$src.hip hsaco/vj_ds41_$k.hsaco --kernarg-map ../repo/ops/kernels/vj_ds41_verify_$abi.abi -- "${flags[@]}" -mllvm -disable-machine-licm >$k.log 2>&1 || { tail -14 $k.log; exit 1; }
 head -6 $k.log
done
