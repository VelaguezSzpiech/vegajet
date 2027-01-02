#!/bin/bash
set -eu
cd ../src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
ulimit -c 0
g++ -std=c++20 -O1 -UNDEBUG -DHY41_TEST_STEP9 -DHY41_TEST_BINDING -I../../synth/src -I. tests/test_hy41_ordered_list.cpp -o $O/list_bind
$O/list_bind
