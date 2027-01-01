#!/bin/bash
# lists.sh   every launch of today's plain arm with @mix through the address guard, three cards, positions 0 to 1300
W=/srv/dev-bulk/builds/hy41/draft2/w4; O=/srv/dev-bulk/builds/hy41/draft2/site; cd $W; export TMPDIR=$O
timeout 400 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists -lpthread || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
timeout 1500 $O/test_lists /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf $A@card@lines@ahead,$A@card@lines@mix@ahead --direct --upto 1300
