#!/bin/bash
O=/srv/dev-bulk/builds/hy41/split9; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; export TMPDIR=$O
U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines@mix
export HY41_DUMP=$O/pairs/dump.txt; cd $O/pairs; timeout 300 $O/test_lists_j $W $U --direct --upto 201 | tail -3 | cut -c1-200
