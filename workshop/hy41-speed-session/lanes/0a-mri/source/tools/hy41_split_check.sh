#!/bin/bash
# hy41_split_check.sh > LOG   All CPU checks of lane split on the modules in OUT. Exit 1 at the first failure.
set -e -o pipefail; cd "$(dirname "$0")/.."; export OUT=${OUT:?}; X=../../light.sh
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2; S=$U+split_q; B=$U+beside; C=$B+split_q
all=$(seq -s, 0 41)
echo "== modules"; (cd $OUT/mod; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet; echo "$(wc -l < SHA256SUMS) modules match SHA256SUMS"); $X tools/hy41_split_build.sh gate; echo "== rounding instructions"; $X tools/hy41_split_build.sh fp
echo "== values, real weights, all layers"; $X $OUT/test_split $W $all; $X $OUT/test_split $W 0,2,41,3 2047
for e in 0 7 20; do echo "== values with $e gate tiles in the first launch"; $X $OUT/test_split $W $all 1027 $e; done
echo "== values of the measuring kernels"; $X $OUT/test_split $W 0,2,3,5 77 all log; $X $OUT/test_split $W 0,2,3,5 77 9 log
echo "== lists"; $X $OUT/test_lists $W $U,$S,$S@log,$B,$C@gate0-0,$C@gate40-20@log,$C@gate24-12@join --direct
for a in $S $C@gate0-0 $C@gate24-12; do echo "== waits $a"; ARM=$a $X tools/hy41_split_build.sh waits; done
echo "ALL PASS"
