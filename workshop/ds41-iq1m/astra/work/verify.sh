set -eu
export TMPDIR=$PWD
for t in "$@"; do
 nice -n19 g++ -O1 -g -std=c++17 -Wall -Wextra -pthread -I../src -I../src/include -I/usr/include/libdrm -fsanitize=address,undefined -no-pie ../src/tests/test_ram_$t.cpp -o $t
 nice -n19 timeout 40 ./$t
 echo PASS $t
done
