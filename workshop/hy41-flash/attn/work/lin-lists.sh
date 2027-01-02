#!/bin/bash
# lin-lists.sh: whole launch lists of the base arm with and without +lin on the CPU: every address, cached list == fresh list, @card/@send/@ahead (through ../../light.sh)
set -e; cd /srv/dev/projects/hy41-flash/attn/src; O=/srv/dev-bulk/builds/hy41/attn/lin; mkdir -p $O; export TMPDIR=$O
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside
g++ -std=c++20 -O2 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists
timeout ${LIMIT:-400} taskset -c 0-5 nice -n 19 $O/test_lists $W ${ARMS:-$B+split_r2@card@send@ahead,$B+split_r2@card@lines@ahead,$B+lin+split_r2@card@send@ahead,$B+lin+split_r2@card@lines@ahead} --direct --upto ${UPTO:-1300}
echo lists done
