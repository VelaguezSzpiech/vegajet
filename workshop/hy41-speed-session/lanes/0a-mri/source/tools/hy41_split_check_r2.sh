#!/bin/bash
# hy41_split_check_r2.sh > LOG   All CPU checks of split_r2 and of the measuring copies on the modules in OUT. Exit 1 at the first failure.
set -e -o pipefail; cd "$(dirname "$0")/.."; export OUT=${OUT:?}; X=../../light.sh
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside
echo "== modules"; (cd $OUT/mod; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet; echo "$(wc -l < SHA256SUMS) modules match SHA256SUMS"); [ $OUT/hy41_engine -nt core/hy41_split_abi.hpp ] && [ $OUT/hy41_engine -nt core/hy41_split_step.hpp ] && echo "engine newer than its headers"
$X tools/hy41_split_build.sh gate-r isa-r
echo "== what a failed exchange leaves"; $X $OUT/test_split_r_fail two
echo "== values, real weights, layers 1..41"; $X $OUT/test_split_r $W $(seq -s, 1 41) two; $X $OUT/test_split_r $W 1,2,5,13,20,29,41 two-log
echo "== lists"; $X $OUT/test_lists $W $U@log@card,$U+split_r2@card,$U+split_r2@log@card --direct
echo "== waits"; ARM=$U+split_r2 $X tools/hy41_split_build.sh waits
echo "ALL PASS"
