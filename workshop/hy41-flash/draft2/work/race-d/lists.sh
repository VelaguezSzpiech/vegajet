#!/bin/bash
# lists.sh   every address of every launch at positions 0 to 2047, the attention cores at far positions, cached lists = fresh
W=/srv/dev-bulk/builds/hy41/draft2/w4; O=/srv/dev-bulk/builds/hy41/draft2/rd; cd $W; export TMPDIR=$O
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists -lpthread || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64; F=@card@lines@mix@ahead@query@last@trips
timeout 2400 $O/test_lists /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf $A$F@core2,$A+downsl$F@gate1@core2 --direct --upto 2048 --far 2048,2049,2050,2051,2055,3000,4095,4096,8191,19999,20003,32768,59998,59999
echo rc=$?
