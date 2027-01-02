#!/bin/bash
# gchecks.sh   module checks and wait model of split9/engg
P=/srv/dev-bulk/builds/hy41/split9/engg; O=$P/chk; cd /srv/dev-bulk/builds/hy41/split9/wk; export TMPDIR=$O
python3 -B tools/hy41_hazard_check.py $P/mod/*.hsaco | tail -2; echo "hazard rc=${PIPESTATUS[0]}"
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/waits || exit 1
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_rows_step.cpp -o $O/rs2 || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
python3 -B tools/hy41_wait_resources.py $P/mod > $O/limits
for x in "$A@card@lines@ahead@query@last@trips@in16@gate1@trips2"; do echo "== ${x#*gu64}"; timeout 280 $O/waits $x < $O/limits | tail -4 | cut -c1-250; echo "waits rc=${PIPESTATUS[0]}"; done
timeout 900 $O/rs2 $A | tail -4 | cut -c1-260; echo "rows rc=${PIPESTATUS[0]}"
