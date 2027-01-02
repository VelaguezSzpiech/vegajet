set -eu
export TMPDIR=$PWD
nice -n19 g++ -O2 -std=c++17 -I../src -I../src/tests/iq_dense_host -Wno-attributes -ffp-contract=off -no-pie -fsanitize=address,undefined ../src/tests/test_iq_gu_pair.cpp -o pair
nice -n19 timeout 35 ./pair
