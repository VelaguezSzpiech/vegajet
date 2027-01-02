#!/bin/bash
# mlists.sh   merged state: lists of the plain step (downsl, engram2) and of the one-row pass of @k4: every address, cached = fresh, positions 0 to 2047 and far ones; then the rows lists
O=/srv/dev-bulk/builds/hy41/split9/engm/chk; cd /srv/dev-bulk/builds/hy41/split9/wk; export TMPDIR=$O
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists -lpthread || exit 1
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_rows_step.cpp -o $O/rs2 || exit 1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
F=@card@lines@ahead@query@last@trips@in16@gate1@core2@trips2
P=/srv/dev-bulk/builds/hy41/split9/engm
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_engram2_wait.cpp core/gguf_reader.cpp -o $O/test_wait -lpthread || exit 1
timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/waits || exit 1
timeout 900 $O/test_wait $A+downsl+engram2 $A+downsl+engram2l; echo "engram2 wait rc=$?"
python3 -B tools/hy41_wait_resources.py $P/mod > $O/limits
for x in "$A+downsl@card@lines@ahead@mix@query@last@trips@gate1@core2@trips2" "$A+downsl@card@lines@ahead@mix@query@last@trips@in16@gate1@core2@trips2" "$A@card@lines@ahead@query@last@trips@in16@gate1@core2@trips2"; do echo "== ${x#*gu64}"; timeout 280 $O/waits $x < $O/limits; echo "waits rc=$?"; done
timeout 900 $O/rs2 $A | tail -4 | cut -c1-260; echo "rows rc=${PIPESTATUS[0]}"
timeout 5400 $O/test_lists /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf $A+downsl+engram2@mix$F,$A+downsl@mix$F,$A$F --direct --upto 2048 --far 2048,2049,2050,2051,2055,3000,4095,4096,8191,19999,20003,32768,59998,59999; echo "lists rc=$?"
