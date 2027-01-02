#!/bin/bash
# lists.sh   today with @query, without and with @trips
W=/srv/dev-bulk/builds/hy41/draft2/w4; O=/srv/dev-bulk/builds/hy41/draft2/att; cd $W; export TMPDIR=$O
timeout 400 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists2 -lpthread || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
timeout 1500 $O/test_lists2 /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf $A@card@lines@mix@ahead@query@trips,$A@card@lines@poll1@ahead@query@trips,$A@card@lines@poll1@ahead@query@last@trips --direct --upto 1300
echo rc=$?
