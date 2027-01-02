#!/bin/bash
# CPU only. Usage: ./check5.sh {objects|moe|ffn|attn|blocks|emu|all} [verified-part1.gguf]
# Build one stage at a time; each compile and each test takes a separate lock.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd)
cd "$W/../src"
export O=/srv/dev-bulk/builds/hy41/prefill/v5
mkdir -p "$O"
export ASAN_OPTIONS=quarantine_size_mb=16:detect_leaks=0
compile() {
  local lock=$1 tag=$2 bin=$3; shift 3
  "$lock" /opt/rocm-6.4.1/lib/llvm/bin/clang++ -std=c++20 -O1 -g0 -mf16c -mavx2 -fsanitize=address -w -Itests/hy41_emu -I. -Iops/kernels "tests/test_hy41_prefill${tag}.cpp" -o "$O/$bin" -fuse-ld=lld "$@"
}
case ${1:-} in
 objects)
   for k in gemm expert moe attn; do "$W/build.sh" ops/kernels/vj_hy41_prefill_$k.hip; done
   python3 -I tools/hy41_prefill_objects.py /opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf "$O" >"$W/objects5.log";;
 moe)
   compile ../../light.sh _moe_emu moe_emu -ffp-contract=off
   ../../light.sh "$O/moe_emu" 32 64 >"$W/moe5b.log" 2>&1;;
 ffn)
   compile ../../light.sh _ffn_emu ffn_guard
   : >"$W/ffn5c.log"
   for L in 30 15 2; do ../../light.sh nice -n 19 ionice -c3 "$O/ffn_guard" "$L" 64 "$O" >>"$W/ffn5c.log" 2>&1; done;;
 attn)
   compile ../../light.sh _attn_emu attn_emu
   : >"$W/attn5c.log"
   for a in '2 480 64 2' '2 992 64 3' '1 0 64 3' '1 1984 64 2' '2 5120 64 22' '1 1984 64 11' '1 0 64 11'; do ../../light.sh "$O/attn_emu" $a >>"$W/attn5c.log" 2>&1; done;;
 emu)
   compile ../../heavy.sh _emu emu -g1
   ../../light.sh "$O/emu" >"$W/emu5.log" 2>&1;;
 blocks)
   [[ -f $2 && -f $(dirname "$2")/VERIFIED-PART1 ]] || exit 2
   compile ../../light.sh _blocks blocks -O0 core/gguf_reader.cpp
   ../../light.sh nice -n 19 ionice -c3 "$O/blocks" "$2" >"$W/blocks5.log" 2>&1;;
 all)
   for k in objects moe ffn attn emu blocks; do "$W/check5.sh" "$k" "$2"; done
   "$W/proof.sh" 64;;
 *) exit 2;;
esac
