#!/bin/bash
# lists.sh   Lists and waits of split_q + @line on the CPU. Through ../../light.sh.
set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/line; export TMPDIR=$O
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside
g++ -std=c++20 -O2 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists
timeout 300 $O/test_lists $W $U+split_q+split_r2@card@line@ahead,$U+split_q+split_r2@log@card@line --direct
g++ -std=c++20 -O2 -w -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/test_waits
echo lists done
