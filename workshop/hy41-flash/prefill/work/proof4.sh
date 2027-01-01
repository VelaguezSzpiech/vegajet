#!/bin/bash
# proof.sh N [O] [S]: CPU proof for N tokens of the kernels in O built from source tree S: address edges of all shapes (light lock), FFN list for two layers (heavy lock:
# full expert tensors). FFN results of an earlier run with the same, newer-than-source test binary count (ffn-proof-N.log). Writes proof-N.ok only if everything passes.
cd /srv/dev/projects/hy41-flash/prefill/work; N=$1; export O=${2:-/srv/dev-bulk/builds/hy41/prefill/v4} S=${3:-/srv/dev/projects/hy41-flash/prefill/src}; l=proof-$N.log; f=ffn-proof-$N.log; rm -f proof-$N.ok
src="$S/ops/kernels/vj_hy41_prefill_gemm.hip $S/ops/kernels/vj_hy41_prefill_expert.hip $S/ops/kernels/vj_hy41_prefill_moe.hip $S/ops/kernels/vj_hy41_prefill_common.hiph $S/core/hy41_prefill.hpp"
for b in $O/emu $O/ffn_emu $O/vj_hy41_prefill_{gemm,expert,moe}.hsaco; do for s in $src; do [ $b -nt $s ] || { echo "$b is older than $s"; exit 1; }; done; done
ASAN_OPTIONS=quarantine_size_mb=16 ../../light.sh $O/emu $N > $l 2>&1
for L in 30 15; do grep -qsE "^PASS FFN layer $L, $N tokens" $f && [ $f -nt $O/ffn_emu ] || ../../heavy.sh env ASAN_OPTIONS=detect_leaks=0 $O/ffn_emu $L $N >> $f 2>&1; done
cat $f >> $l; tail -8 $l | cut -c1-260
grep -q "^PASS addresses for $N tokens" $l && [ $(grep -cE "^PASS FFN layer (30|15), $N tokens" $l) -ge 2 ] && ! grep -qE 'FAIL|WRONG|ERROR|error|Killed' $l && sha256sum $O/*.hsaco $src > proof-$N.ok; ls proof-$N.ok
