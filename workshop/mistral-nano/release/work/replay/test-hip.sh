set -eu
cd /srv/dev-bulk/builds/m5n/release/src
export TMPDIR=$PWD/../work/replay
nice -n 15 g++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-strict-aliasing -I. tests/m5n_replay_hip.cpp -o "$TMPDIR/hip-emu"
time nice -n15 "$TMPDIR/hip-emu"
