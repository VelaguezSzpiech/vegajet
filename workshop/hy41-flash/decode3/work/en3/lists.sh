#!/bin/bash
# lists.sh [UPTO]   every address of every launch, cached lists = fresh; 1. dumps of position 100
W=/srv/dev-bulk/builds/hy41/decode3/w-en3; O=/srv/dev-bulk/builds/hy41/decode3/en3; H=/srv/dev/projects/hy41-flash/heavy.sh; cd $W; export TMPDIR=$O
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists -lpthread || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64+downsl; F=@card@lines@mix@ahead@query@last@trips@gate1@t2last@t2qk@in16@t2out; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
for a in base:$A en3:$A+engram3; do HY41_DUMP=$O/dump-${a%%:*} timeout 200 $O/test_lists $M ${a#*:}$F --direct --upto 102 || echo dump failed; done
timeout 2400 $O/test_lists $M $A+engram3$F,$A+engram3l$F,$A+engram2$F,$A+engram3@card@lines@mix@ahead@query@last --direct --upto ${1:-1100}
echo rc=$?
