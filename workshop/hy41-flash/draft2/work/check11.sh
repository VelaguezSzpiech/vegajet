#!/bin/bash
# check11.sh   lists and waits of @last, @next and both together, from w5
B=/srv/dev-bulk/builds/hy41/draft2; R=/srv/dev/projects/hy41-flash; O=$B/eng11/t; export TMPDIR=$O; cd $B/w5
S=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
$R/heavy.sh g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/lists || exit 1
$R/heavy.sh g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/waits || exit 1
python3 -B tools/hy41_wait_resources.py $B/eng11/mod > $O/limits
A=$S@card@lines
: > $R/draft2/work/check11.out; exec > >(tee -a $R/draft2/work/check11.out)
$R/heavy.sh timeout 1500 $O/lists $W $A@mix@ahead,$A@mix@ahead@last,$A@next@ahead,$A@mix@ahead@query,$A@next@ahead@last@query,$S+down64+join64@card@lines@next@ahead@last --direct 2>&1 | cut -c1-220; echo "lists rc=${PIPESTATUS[0]}"
for f in @mix @mix@last @next @next@last; do echo "== $f"; timeout 280 $O/waits ${S%+gu64}@card@lines@ahead$f < $O/limits 2>&1 | tail -n 12 | cut -c1-220; echo "waits rc=${PIPESTATUS[0]}"; done
