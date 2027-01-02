#!/bin/bash
# lists.sh [UPTO]   every address of every launch, cached lists = fresh; 1. dumps of position 100
W=/srv/dev-bulk/builds/hy41/decode3/w-en2; O=/srv/dev-bulk/builds/hy41/decode3/en2; H=/srv/dev/projects/hy41-flash/heavy.sh; cd $W; export TMPDIR=$O
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists -lpthread || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64; F=@card@lines@mix@ahead@query@last@trips; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
for a in base:$A en2:$A+engram2 en2l:$A+engram2l; do HY41_DUMP=$O/dump-${a%%:*} timeout 200 $O/test_lists $M ${a#*:}$F --direct --upto 102 > /dev/null || echo dump failed; done
timeout 2400 $O/test_lists $M $A+engram2$F,$A+engram2l$F,$A+downsl+engram2$F@gate1@core2,$A+downsl+engram2l$F@gate1@core2,$A+engram2@card@lines@mix@ahead@query@last --direct --upto ${1:-1100}
echo rc=$?
