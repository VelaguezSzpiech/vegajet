#!/bin/bash
# wait.sh   wait model of passes over 1 to 4 rows with the built modules (split9/engg and the new ones), and the older tests of the same code
B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en3k; H=/srv/dev/projects/hy41-flash; cd $B/decode3/w-en3k; export TMPDIR=$E; X="$H/heavy.sh g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I."
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
mkdir -p $E/all; ln -sf $B/split9/engg/mod/*.hsaco $E/all/; ln -sf $B/decode3/hand-en3/mod/vj_hy41_engram[23].hsaco $E/mod/mod/vj_hy41_engram3_rows.hsaco $E/all/
(cd $E/all; for f in *.hsaco; do echo "$(sha256sum < $f | cut -c1-64) $(stat -Lc %s $f) $f"; done > SHA256SUMS)
python3 -B tools/hy41_wait_resources.py $E/all > $E/limits || exit 1
$X tests/test_hy41_rows_wait.cpp -o $E/rows_wait || exit 1; $H/heavy.sh timeout 900 $E/rows_wait $A < $E/limits; echo "wait rc=$?"
$X tests/test_hy41_rows_step.cpp -o $E/rows_step || exit 1; $H/heavy.sh timeout 900 $E/rows_step $A | tail -3 | cut -c1-250; echo "rows_step rc=${PIPESTATUS[0]}"
