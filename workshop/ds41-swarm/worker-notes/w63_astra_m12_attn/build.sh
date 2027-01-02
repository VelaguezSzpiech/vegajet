#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
r=$(realpath ../repo); k=$r/ops/kernels; t=/srv/dev/opt/therock-7.12
export PATH=$t/llvm/bin:/opt/rocm/llvm/bin:$PATH
exec 9<../locks/compile_slot0.lock 8<../locks/compile_0.lock 7<../compile_0.lock
flock 9; flock 8; flock 7
for n in "$@"; do
 b=vj_ds41_verify_$n; src=${b%_m12}.hip; flags=(); abi=macro
 if [[ $n == woa* ]]; then flags=(-DVJ_VERIFY_M12 -mllvm -disable-machine-licm); abi=m12; fi
 nice -n 15 "$t/bin/hipcc" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$r" -I "$k" "${flags[@]}" -o $b.bundle "$src"
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$b.bundle --output=$b.hsaco --unbundle
 llvm-readelf --notes $b.hsaco >$b.hsaco.notes
 llvm-objdump -d $b.hsaco >$b.hsaco.isa
 grep -E 'vgpr_count|sgpr_count|segment_fixed_size|spill_count' $b.hsaco.notes
 python3 "$r/tools/vj_strict_gate.py" --audit $b.hsaco
 "$r/build-gpu/vj_hsaco_gate" $b.hsaco
 "$r/build-gpu/vj_isa_scan" $b.hsaco
 python3 "$r/tools/vj_strict_gate.py" --max-vgpr 40 --max-lds 12288 --kernarg-map "$k/vj_ds41_verify_$abi.abi" --src "$src" $b.hsaco
done
