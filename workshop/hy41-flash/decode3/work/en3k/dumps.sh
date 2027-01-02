#!/bin/bash
# dumps.sh   launches of the merged pass over 2, 3, 4 rows on card 0 (split's rowdump, all forms of today)
B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en3k; export TMPDIR=$E; H=/srv/dev/projects/hy41-flash; cd $B/decode3/w-en3k
$H/heavy.sh g++ -std=c++20 -O1 -w -DKTRIPS -I. $H/split/work/krow/rowdump.cpp core/gguf_reader.cpp -o $E/rowdump -lpthread || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
for k in 2 3 4; do $E/rowdump /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf $A $k once,rmq,trips $E/k$k.txt; grep " 1[01] .*close\| 11 .*engram\| 11 .*rk_site" $E/k$k.txt | cut -c1-110; done
