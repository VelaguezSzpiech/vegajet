#!/bin/bash
# chain.sh   engine and gate, folder, code list test, CPU replay of the run
W=/srv/dev/projects/hy41-flash/decode3/work/en3k; B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en3k; cd $W
./engine.sh > engine.log 2>&1; grep "^gate\|REFUS\|^rc" engine.log; ./hand.sh
cd $B/decode3/w-en3k; export TMPDIR=$E; mkdir -p $E/pack; /srv/dev/projects/hy41-flash/heavy.sh g++ -std=c++20 -O2 -w -I. tests/test_hy41_code_pack.cpp core/hsaco_bundle.cpp -o $E/pack/cp 2>$E/pack/err || /srv/dev/projects/hy41-flash/heavy.sh g++ -std=c++20 -O2 -w -I. tests/test_hy41_code_pack.cpp -o $E/pack/cp || exit 1
/srv/dev/projects/hy41-flash/sim.sh timeout 1500 python3 -B tests/test_hy41_code_pack.py $E/pack/cp $B/decode3/hand-en3k/mod $B/decode3/hand-en3k/pack-krow-en3.txt $E/pack > $W/pack.log 2>&1; echo "pack rc=$?"; tail -2 $W/pack.log | cut -c1-300
$W/replay.sh 127 1; echo chain done
