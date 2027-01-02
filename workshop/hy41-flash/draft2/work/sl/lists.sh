#!/bin/bash
# lists.sh   every address of every launch, today and with downsl / downsl384
W=/srv/dev-bulk/builds/hy41/draft2/w4; O=/srv/dev-bulk/builds/hy41/draft2/sl; cd $W; export TMPDIR=$O
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists -lpthread || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
timeout 2400 $O/test_lists $M $A+down64@card@lines@mix@ahead@query@last@trips,$A+downsl@card@lines@mix@ahead@query@last@trips@gate1,$A+downsl384@card@lines@mix@ahead@query@last@trips,$A@card@lines@mix@ahead@query@last@trips@gate1 --direct --upto 1300
echo rc=$?
