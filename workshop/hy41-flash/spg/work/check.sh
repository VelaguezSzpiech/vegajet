#!/bin/bash
set -euo pipefail
cd "$DEV_PROJECTS/hy41-flash/spg/src"
o=$DEV_BULK/builds/hy41/s1227b/spg
export TMPDIR=$o/tmp
for t in document serve prefix; do
  g++ -std=c++20 -O1 -DHY41_SESSION_CACHE -I. "tests/test_hy41_$t.cpp" -o "$o/$t"
  "$o/$t"
done
g++ -std=c++20 -O1 -I. tests/test_hy41_serve.cpp -o "$o/default"; "$o/default"
python3 -B tests/hy41_sprint/test_session_policy.py
g++ -std=c++20 -O2 -Wall -Wextra -I. tests/test_hy41_sessions.cpp core/hy41_sessions.cpp -lcrypto -o "$o/test"; "$o/test"
clang++ -std=c++20 -O1 -g -fsanitize=address,undefined -I. tests/test_hy41_sessions.cpp core/hy41_sessions.cpp -lcrypto -o "$o/san"
ASAN_OPTIONS=quarantine_size_mb=16 "$o/san"
