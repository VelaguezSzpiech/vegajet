#!/bin/bash
# parts-test.sh build | lists    switch +parts: lists of all layers, cards and positions, address guard, list tool. build through ../light.sh, lists through ../sim.sh
set -o pipefail; cd /srv/dev/projects/hy41-flash/ffn/parts; O=/srv/dev-bulk/builds/hy41/ffn/parts; export TMPDIR=$O
if [ $1 = build ]; then set -e; g++ -std=c++20 -O2 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists; g++ -std=c++20 -O1 -w -I. tools/hy41_arm_list.cpp core/gguf_reader.cpp -o $O/arm_list; echo tests built; exit; fi
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2
timeout 900 $O/test_lists $W $U@card@lines@ahead,$U+parts@card@lines@ahead --direct 2>&1; echo "lists rc $?"
for a in $U $U+parts; do $O/arm_list $a@card@lines > $O/list-$a.txt || echo arm_list FAIL; done; diff $O/list-$U.txt $O/list-$U+parts.txt | head -12; diff $O/list-$U.txt $O/list-$U+parts.txt | grep -c '^>'
