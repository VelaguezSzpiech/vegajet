#!/bin/bash
# hy41_split_check_r.sh > LOG   All CPU checks of part B (split_r) on the modules in OUT. Exit 1 at the first failure.
set -e -o pipefail; cd "$(dirname "$0")/.."; export OUT=${OUT:?}; X=../../light.sh
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2; B=$U+beside
echo "== modules"; (cd $OUT/mod; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet; echo "$(wc -l < SHA256SUMS) modules match SHA256SUMS"); $X tools/hy41_split_build.sh gate gate-r isa-r
echo "== what a failed exchange leaves"; $X $OUT/test_split_r_fail
echo "== values, real weights, layers 1..41"; $X $OUT/test_split_r $W $(seq -s, 1 41)
echo "== lists"; $X $OUT/test_lists $W $U+split_r,$U+split_q+split_r,$B+split_q+split_r@gate24-12,$B+split_q+split_r@gate24-12@join --direct
for a in $U+split_r $U+split_q+split_r $B+split_q+split_r@gate24-12; do echo "== waits $a"; ARM=$a $X tools/hy41_split_build.sh waits; done
echo "ALL PASS"
