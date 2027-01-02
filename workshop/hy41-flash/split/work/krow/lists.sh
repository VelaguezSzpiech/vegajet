#!/bin/bash
# lists.sh   lists of the one-row pass with the forms of @k4 arms: every address, cached = fresh, positions 0 to 2047 and far ones; then the rows lists
O=/srv/dev-bulk/builds/hy41/split9/krow; cd /srv/dev-bulk/builds/hy41/split9/wk; export TMPDIR=$O
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists -lpthread || exit 1
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_rows_step.cpp -o $O/rs2 || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
timeout 2400 $O/test_lists /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf $A@card@lines@ahead@query@last@trips@gate1,$A@card@lines@ahead@query@last@trips@in16@gate1 --direct --upto 2048 --far 2048,2049,2050,2051,2055,3000,4095,4096,8191,19999,20003,32768,59998,59999; echo "lists rc=$?"
timeout 900 $O/rs2 $A | tail -4 | cut -c1-260; echo "rows rc=${PIPESTATUS[0]}"
