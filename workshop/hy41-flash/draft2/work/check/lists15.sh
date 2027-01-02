#!/bin/bash
# lists15.sh   wait order and addresses of the raw8 arm with everything (w5)
W=/srv/dev-bulk/builds/hy41/draft2/w5; O=/srv/dev-bulk/builds/hy41/draft2/eng15/chk; H=/srv/dev/projects/hy41-flash/heavy.sh; cd $W; export TMPDIR=$O
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64+downsl; F=@card@lines@mix@ahead@query@last@trips@gate1@core2@trips2
G="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I."
$H timeout 500 $G tests/test_hy41_engram2_wait.cpp core/gguf_reader.cpp -o $O/test_wait -lpthread || exit 1
$H timeout 900 $O/test_wait $A+engram2 $A+engram2l; echo "wait rc=$?"
$H timeout 500 $G tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists -lpthread || exit 1
$H timeout 2400 $O/test_lists $M $A+engram2$F,$A$F --direct --upto 900; echo "lists rc=$?"
