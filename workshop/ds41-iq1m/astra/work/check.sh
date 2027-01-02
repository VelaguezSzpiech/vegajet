#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
for t in "$@"; do
 nice -n19 g++ -O1 -g -std=c++17 -Wall -Wextra -Werror -pthread -I../src -fsanitize=address,undefined -no-pie ../src/tests/test_ram_$t.cpp -o "$t"
 nice -n19 timeout 50 ./$t
 echo PASS $t
done
