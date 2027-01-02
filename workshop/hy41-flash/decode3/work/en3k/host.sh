#!/bin/bash
# host.sh   the host test (lists, addresses, refusals) and, with it, the new lists of every card and row count for the simulator
B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en3k; export TMPDIR=$E; H=/srv/dev/projects/hy41-flash; cd $B/decode3/w-en3k; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
$H/heavy.sh g++ -std=c++20 -O1 -w -I. tests/test_hy41_engram3_rows.cpp core/gguf_reader.cpp -o $E/test_en3_rows -lpthread || exit 1
$H/heavy.sh timeout 900 $E/test_en3_rows $M || exit 1
[ "$1" = dump ] && for c in 0 1 2; do for k in 2 3 4; do $H/heavy.sh $E/test_en3_rows $M $c $k $E/new-c$c-k$k.txt | tail -1; done; done
