#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/src
b=/srv/dev-bulk/builds/hy41/draft
../../light.sh g++ -O2 -std=c++20 -march=native -ffp-contract=off -DHY41_EMU -I. tests/test_hy41_draft_exec.cpp -o $b/checkblock
for pos in 1 16 1200; do
  ../../light.sh /usr/bin/time -f 'elapsed=%e maxrss=%M' $b/checkblock "$pos"
done
echo 'PASS all block cases'
